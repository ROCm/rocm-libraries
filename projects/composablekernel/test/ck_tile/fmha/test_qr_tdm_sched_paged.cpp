// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha.hpp"
#include "fmha_reference.hpp"
#include "fmha_test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace ck_tile;

// ---------------------------------------------------------------------------
// Shared harness: run the dense and paged qr_tdm_sched kernels on identical
// logical Q/K/V content and compare the outputs.
// ---------------------------------------------------------------------------

#if defined(CK_TILE_FMHA_QR_TDM_SCHED_PAGED_TEST_FP16)
using Data = ck_tile::fp16_t;
#else
using Data = ck_tile::bf16_t;
#endif
constexpr int kHeadDim  = 128;
constexpr int kHeadDimV = 128;

void CheckHip(hipError_t rc)
{
    if(rc != hipSuccess)
        throw std::runtime_error(hipGetErrorString(rc));
}

template <typename T>
struct Buffer
{
    T* ptr = nullptr;
    explicit Buffer(std::size_t count)
    {
        CheckHip(hipMalloc(&ptr, std::max(count, std::size_t{1}) * sizeof(T)));
    }
    ~Buffer()
    {
        if(ptr)
            (void)hipFree(ptr);
    }
    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;
    void Upload(const std::vector<T>& values)
    {
        if(!values.empty())
            CheckHip(
                hipMemcpy(ptr, values.data(), values.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    void Download(std::vector<T>& values)
    {
        if(!values.empty())
            CheckHip(
                hipMemcpy(values.data(), ptr, values.size() * sizeof(T), hipMemcpyDeviceToHost));
    }
};

// Plain (batch, head, seq, dim) contiguous layout: heads do not interleave
// within a row. Used for both the dense tensors and the logical (pre-paging)
// view of K/V -- the paged side scatters this same logical content into
// per-page-per-head physical blocks using the same row/dim convention.
std::size_t Offset(int b, int h, int s, int d, int heads, int rows, int dim)
{
    return ((static_cast<std::size_t>(b) * heads + h) * rows + s) * dim + d;
}

// Deterministic sin/cos based generator so dense and paged runs can be given
// bit-identical logical content from independent calls with the same
// (batch, heads, rows, dim, phase) arguments.
std::vector<Data> make_input(int batch, int heads, int rows, int dim, int phase)
{
    std::vector<Data> values(static_cast<std::size_t>(batch) * heads * rows * dim);
    for(int b = 0; b < batch; ++b)
        for(int h = 0; h < heads; ++h)
            for(int s = 0; s < rows; ++s)
                for(int d = 0; d < dim; ++d)
                {
                    const float value =
                        0.35f * std::sin((s + 1) * (0.061f + phase * 0.017f) + (d + 1) * 0.137f +
                                         h * 0.53f + b * 0.29f) +
                        0.11f * std::cos((s + 1) * (d % 7 + 1) * 0.031f + phase * 0.4f);
                    values[Offset(b, h, s, d, heads, rows, dim)] =
                        ck_tile::type_convert<Data>(value);
                }
    return values;
}

std::vector<float> Decode(const std::vector<Data>& input)
{
    std::vector<float> output(input.size());
    std::transform(input.begin(), input.end(), output.begin(), [](Data value) {
        return ck_tile::type_convert<float>(value);
    });
    return output;
}

std::vector<std::int32_t> make_shuffled_block_table(int num_pages)
{
    if(num_pages < 2)
        throw std::invalid_argument(
            "make_shuffled_block_table requires num_pages >= 2: no non-identity "
            "permutation exists for fewer than 2 pages, and an identity table "
            "would make every paged-vs-dense comparison in this file vacuous");

    std::vector<std::int32_t> table(static_cast<std::size_t>(num_pages));
    std::iota(table.begin(), table.end(), 0);

    auto is_identity = [&]() {
        for(std::size_t p = 0; p < table.size(); ++p)
            if(table[p] != static_cast<std::int32_t>(p))
                return false;
        return true;
    };

    // A fixed-seed shuffle can land on the identity permutation for small n. Keep drawing
    // from the same generator until the result moves something, then fall back to a rotate
    // by 1, which is not the identity for any n >= 2.
    std::mt19937 gen{0xC0FFEE};
    int attempt = 0;
    do
    {
        std::shuffle(table.begin(), table.end(), gen);
    } while(is_identity() && ++attempt < 8);
    if(is_identity())
        std::rotate(table.begin(), table.begin() + 1, table.end());

    return table;
}

enum class MaskKind
{
    None,
    Causal,
    SlidingWindow
};

// (window_size_left, window_size_right) for a MaskKind, same convention as LaunchBatch.
std::pair<ck_tile::index_t, ck_tile::index_t> WindowFor(MaskKind kind, int window)
{
    if(kind == MaskKind::Causal)
        return {-1, 0};
    if(kind == MaskKind::SlidingWindow)
        return {window, 0};
    return {-1, -1};
}

struct FwdResult
{
    std::vector<float> out;
    std::vector<float> lse;
    // False if a store reached the NaN-filled O padding (see OLayout).
    bool o_padding_intact = true;
};

// O buffer layout for LaunchBatch: row_pad extra elements per row and spare_rows extra rows per
// head, both NaN-filled so stores outside the logical rows/columns are detected. out is always
// returned compact as [batch][nhead][seqlen_q][hdim_v].
struct OLayout
{
    int row_pad    = 0;
    int spare_rows = 0;
};

// Guards against a comparison test passing vacuously because both kernels
// wrote nothing (e.g. an unlaunched kernel, an all-zero-initialized output
// buffer never actually written to): every ASSERT_EQ(dense.out[i],
// paged.out[i]) in this file would pass on all-zero buffers just as readily
// as on a genuine match.
void AssertNotAllZero(const std::vector<float>& values, const char* what)
{
    const bool any_nonzero =
        std::any_of(values.begin(), values.end(), [](float v) { return v != 0.0f; });
    ASSERT_TRUE(any_nonzero) << what << " is all zero; comparison would be vacuous";
}

void AssertAllFinite(const std::vector<float>& values, const char* what)
{
    const bool all_finite =
        std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
    ASSERT_TRUE(all_finite) << what << " contains a non-finite value";
}

using Epilogue =
    ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<float, Data, true, true>>;

template <bool Group, bool Mask, bool Lse>
using BaseModelFor =
    typename ck_tile::test::Model<kHeadDim, Group, Mask, Lse, Data, kHeadDim, kHeadDimV>::Problem;

// ck_tile::test::Model has no Sink or key-padding parameter and always builds
// its Traits with kHasSink=false and kPadSeqLenK=true. Reuse every other field off BaseModelFor via
// inheritance and override only kHasSink, so the dense problem's own Traits (not just the paged
// specialization below) actually compiles in the kHasSink==true branches instead of silently
// leaving them dead code.
template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
struct TraitsFor : BaseModelFor<Group, Mask, Lse>::Traits
{
    static constexpr bool kHasSink    = Sink;
    static constexpr bool kPadSeqLenK = KPad;
};

template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using ProblemFor = ck_tile::BlockFmhaPipelineProblem<
    typename BaseModelFor<Group, Mask, Lse>::QDataType,
    typename BaseModelFor<Group, Mask, Lse>::KDataType,
    typename BaseModelFor<Group, Mask, Lse>::VDataType,
    typename BaseModelFor<Group, Mask, Lse>::SaccDataType,
    typename BaseModelFor<Group, Mask, Lse>::SMPLComputeDataType,
    typename BaseModelFor<Group, Mask, Lse>::BiasDataType,
    typename BaseModelFor<Group, Mask, Lse>::RandValOutputDataType,
    typename BaseModelFor<Group, Mask, Lse>::LSEDataType,
    typename BaseModelFor<Group, Mask, Lse>::PDataType,
    typename BaseModelFor<Group, Mask, Lse>::OaccDataType,
    typename BaseModelFor<Group, Mask, Lse>::ODataType,
    typename BaseModelFor<Group, Mask, Lse>::BlockFmhaShape,
    Group,
    typename BaseModelFor<Group, Mask, Lse>::AttentionVariant,
    typename BaseModelFor<Group, Mask, Lse>::FmhaMask,
    BaseModelFor<Group, Mask, Lse>::kUseTrLoad,
    TraitsFor<Group, Mask, Sink, Lse, KPad>>;

template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using PolicyFor = ck_tile::test::Policy<ProblemFor<Group, Mask, Sink, Lse, KPad>>;

template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using DensePipelineFor =
    ck_tile::BlockFmhaPipelineQRKSVSTdmSched<ProblemFor<Group, Mask, Sink, Lse, KPad>,
                                             PolicyFor<Group, Mask, Sink, Lse, KPad>>;

// The problem and traits types the pagedkv_prefill codegen instantiates, with the flags of
// ProblemFor.
template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using PagedTraitsFor =
    ck_tile::TileFmhaFwdPagedKVTraits<ProblemFor<Group, Mask, Sink, Lse, KPad>::kPadSeqLenQ,
                                      ProblemFor<Group, Mask, Sink, Lse, KPad>::kPadSeqLenK,
                                      ProblemFor<Group, Mask, Sink, Lse, KPad>::kPadHeadDimQ,
                                      ProblemFor<Group, Mask, Sink, Lse, KPad>::kPadHeadDimV,
                                      false, // kHasLogitsSoftCap
                                      ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                      false, // kHasBiasGrad
                                      Lse,
                                      true,  // kIsPagedKV
                                      false, // kDoFp8StaticQuant
                                      ProblemFor<Group, Mask, Sink, Lse, KPad>::kBlockPerCu,
                                      false, // kSkipMinSeqlenQ
                                      Sink>;

template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using PagedProblemFor = ck_tile::BlockFmhaFwdPagedKVPipelineProblem<
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::QDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::KDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::VDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::SaccDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::SMPLComputeDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::BiasDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::LSEDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::PDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::OaccDataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::ODataType,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::BlockFmhaShape,
    Group,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::AttentionVariant,
    typename ProblemFor<Group, Mask, Sink, Lse, KPad>::FmhaMask,
    PagedTraitsFor<Group, Mask, Sink, Lse, KPad>>;

template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using PagedPolicyFor = ck_tile::test::Policy<PagedProblemFor<Group, Mask, Sink, Lse, KPad>>;

template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using PagedPipelineFor =
    ck_tile::BlockFmhaPipelineQRKSVSTdmSched<PagedProblemFor<Group, Mask, Sink, Lse, KPad>,
                                             PagedPolicyFor<Group, Mask, Sink, Lse, KPad>>;

template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using DenseKernelFor =
    ck_tile::FmhaFwdKernel<DensePipelineFor<Group, Mask, Sink, Lse, KPad>, Epilogue>;

template <bool Group, bool Mask, bool Sink, bool Lse, bool KPad = true>
using PagedKernelFor =
    ck_tile::FmhaFwdPagedKVKernel<PagedPipelineFor<Group, Mask, Sink, Lse, KPad>, Epilogue>;

// The codegen blob name carries the pipeline name, so the paged instances must not share
// the dense one.
TEST(QrTdmSchedPaged, PipelineNameDiffersFromDense)
{
    constexpr const char* paged = PagedPipelineFor<false, false, false, false>::name;
    constexpr const char* dense = DensePipelineFor<false, false, false, false>::name;
    EXPECT_STREQ(paged, "qr_pagedkv_tdm_sched");
    EXPECT_STREQ(dense, "qr_tdm_sched");
}

template <typename Kernel>
void LaunchDirect(const typename Kernel::Kargs& kargs,
                  const ck_tile::stream_config& stream,
                  dim3 grids)
{
    ck_tile::launch_kernel(stream,
                           ck_tile::make_kernel<Kernel::kBlockPerCu, ck_tile::gfx125_t>(
                               Kernel{}, grids, Kernel::BlockSize(), 0, kargs));
    CheckHip(hipGetLastError());
    CheckHip(hipDeviceSynchronize());
}

// Batch-mode (fixed seqlen across the batch) dense/paged launcher, templated
// on whether it should run the paged kernel, whether a mask is active,
// whether the compile-time sink branches are present, and whether LSE is
// written out.
// Optional parts of a LaunchBatch run.
struct BatchOptions
{
    bool key_length_ptr = false; // key length through seqlen_k_ptr, with a spare NaN page
    int nhead_k         = 0;     // K/V heads when fewer than the query heads (0: the same)
    bool sink_logit     = false; // pass sink_ptr, one virtual-sink logit per query head
};

template <bool IsPaged, bool Mask, bool Sink, bool Lse, bool KPad = true>
FwdResult LaunchBatch(int batch,
                      int nhead,
                      int seqlen_q,
                      int seqlen_k,
                      int hdim,
                      int page_block_size,
                      bool shuffle,
                      MaskKind mask_kind,
                      int window,
                      int sink,
                      const OLayout& o_layout    = {},
                      const BatchOptions& option = {})
{
    const bool key_length_ptr = option.key_length_ptr;
    const int nhead_k         = option.nhead_k > 0 ? option.nhead_k : nhead;
    if(hdim != kHeadDim)
        throw std::invalid_argument("harness only supports hdim=128 (fixed tile geometry)");
    constexpr int hdim_v = kHeadDimV;

    const auto q          = make_input(batch, nhead, seqlen_q, kHeadDim, 0);
    const auto k          = make_input(batch, nhead_k, seqlen_k, kHeadDim, 1);
    const auto v          = make_input(batch, nhead_k, seqlen_k, hdim_v, 2);
    const bool o_padded   = o_layout.row_pad != 0 || o_layout.spare_rows != 0;
    const int o_row_elems = hdim_v + o_layout.row_pad;
    const int o_head_rows = seqlen_q + o_layout.spare_rows;
    std::vector<Data> o(
        static_cast<std::size_t>(batch) * nhead * o_head_rows * o_row_elems,
        ck_tile::type_convert<Data>(o_padded ? std::numeric_limits<float>::quiet_NaN() : 0.0f));
    std::vector<float> lse(static_cast<std::size_t>(batch) * nhead * seqlen_q, 0.0f);

    const float scale_s = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    const ck_tile::index_t stride_q       = kHeadDim;
    const ck_tile::index_t nhead_stride_q = static_cast<ck_tile::index_t>(seqlen_q) * kHeadDim;
    const ck_tile::index_t batch_stride_q = static_cast<ck_tile::index_t>(nhead) * nhead_stride_q;
    const ck_tile::index_t stride_o       = o_row_elems;
    const ck_tile::index_t nhead_stride_o =
        static_cast<ck_tile::index_t>(o_head_rows) * o_row_elems;
    const ck_tile::index_t batch_stride_o   = static_cast<ck_tile::index_t>(nhead) * nhead_stride_o;
    const ck_tile::index_t nhead_stride_lse = seqlen_q;
    const ck_tile::index_t batch_stride_lse = static_cast<ck_tile::index_t>(nhead) * seqlen_q;

    ck_tile::index_t window_left  = -1;
    ck_tile::index_t window_right = -1;
    ck_tile::index_t sink_size    = 0;
    ck_tile::index_t mask_type =
        static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT);
    if constexpr(Mask)
    {
        if(mask_kind == MaskKind::Causal)
        {
            window_left  = -1;
            window_right = 0;
        }
        else // SlidingWindow
        {
            window_left  = window;
            window_right = 0;
        }
        sink_size = sink;
    }

    Buffer<Data> qb(q.size()), ob(o.size());
    qb.Upload(q);
    ob.Upload(o);
    Buffer<float> lb(Lse ? lse.size() : std::size_t{1});
    if constexpr(Lse)
        lb.Upload(lse);

    // One virtual-sink logit per query head.
    std::vector<float> sink_logit(static_cast<std::size_t>(nhead));
    for(int h = 0; h < nhead; ++h)
        sink_logit[static_cast<std::size_t>(h)] = 0.5f + 0.25f * static_cast<float>(h);
    Buffer<float> sink_logit_buf(sink_logit.size());
    sink_logit_buf.Upload(sink_logit);

    const ck_tile::stream_config stream{nullptr, false, 0, 0, 1};

    if constexpr(IsPaged)
    {
        // The pool holds whole pages. Rows past seqlen_k stay NaN: the kernel must not read
        // them, and a NaN V row would reach the output even where the score is masked. With
        // key_length_ptr the pool has a spare page per batch and the kernel gets the key length
        // through seqlen_k_ptr, with seqlen_k as the capacity.
        const int pages_per_batch =
            (seqlen_k + page_block_size - 1) / page_block_size + (key_length_ptr ? 1 : 0);
        const int total_pages = batch * pages_per_batch;

        const std::vector<std::int32_t> block_table = [&] {
            if(shuffle)
                return make_shuffled_block_table(total_pages);
            std::vector<std::int32_t> identity(static_cast<std::size_t>(total_pages));
            std::iota(identity.begin(), identity.end(), 0);
            return identity;
        }();

        const std::size_t page_elems_k =
            static_cast<std::size_t>(nhead_k) * page_block_size * kHeadDim;
        const std::size_t page_elems_v =
            static_cast<std::size_t>(nhead_k) * page_block_size * hdim_v;
        const Data slack = ck_tile::type_convert<Data>(std::numeric_limits<float>::quiet_NaN());
        std::vector<Data> k_phys(static_cast<std::size_t>(total_pages) * page_elems_k, slack);
        std::vector<Data> v_phys(static_cast<std::size_t>(total_pages) * page_elems_v, slack);

        for(int b = 0; b < batch; ++b)
            for(int h = 0; h < nhead_k; ++h)
                for(int lp = 0; lp < pages_per_batch; ++lp)
                {
                    const std::int32_t physical =
                        block_table[static_cast<std::size_t>(b) * pages_per_batch + lp];
                    for(int row = 0; row < page_block_size; ++row)
                    {
                        const int s = lp * page_block_size + row;
                        if(s >= seqlen_k)
                            break;
                        const std::size_t page_base_k =
                            static_cast<std::size_t>(physical) * page_elems_k +
                            static_cast<std::size_t>(h) * page_block_size * kHeadDim +
                            static_cast<std::size_t>(row) * kHeadDim;
                        const std::size_t page_base_v =
                            static_cast<std::size_t>(physical) * page_elems_v +
                            static_cast<std::size_t>(h) * page_block_size * hdim_v +
                            static_cast<std::size_t>(row) * hdim_v;
                        for(int d = 0; d < kHeadDim; ++d)
                            k_phys[page_base_k + d] =
                                k[Offset(b, h, s, d, nhead_k, seqlen_k, kHeadDim)];
                        for(int d = 0; d < hdim_v; ++d)
                            v_phys[page_base_v + d] =
                                v[Offset(b, h, s, d, nhead_k, seqlen_k, hdim_v)];
                    }
                }

        Buffer<Data> kb(k_phys.size()), vb(v_phys.size());
        kb.Upload(k_phys);
        vb.Upload(v_phys);
        Buffer<std::int32_t> table_buf(block_table.size());
        table_buf.Upload(block_table);
        Buffer<std::int32_t> key_length_buf(static_cast<std::size_t>(batch));
        key_length_buf.Upload(std::vector<std::int32_t>(static_cast<std::size_t>(batch), seqlen_k));

        fmha_fwd_pagedkv_args args{};
        args.q_ptr    = qb.ptr;
        args.k_ptr    = kb.ptr;
        args.v_ptr    = vb.ptr;
        args.bias_ptr = nullptr;
        args.lse_ptr  = Lse ? static_cast<void*>(lb.ptr) : nullptr;
        args.o_ptr    = ob.ptr;

        args.block_table_ptr          = table_buf.ptr;
        args.batch_stride_block_table = pages_per_batch;
        args.page_block_size          = page_block_size;
        args.is_gappy                 = false;
        args.cache_batch_idx          = nullptr;

        args.seqstart_q_ptr = nullptr;
        args.seqstart_k_ptr = nullptr;
        args.seqlen_k_ptr   = key_length_ptr ? key_length_buf.ptr : nullptr;
        args.sink_ptr       = option.sink_logit ? sink_logit_buf.ptr : nullptr;

        args.seqlen_q     = seqlen_q;
        args.seqlen_k     = key_length_ptr ? pages_per_batch * page_block_size : seqlen_k;
        args.batch        = batch;
        args.max_seqlen_q = seqlen_q;
        args.hdim_q       = kHeadDim;
        args.hdim_v       = hdim_v;
        args.nhead_q      = nhead;
        args.nhead_k      = nhead_k;

        args.scale_s         = scale_s;
        args.scale_p         = 1.0f;
        args.scale_o         = 1.0f;
        args.logits_soft_cap = 0.0f;

        args.stride_q    = stride_q;
        args.stride_k    = kHeadDim;
        args.stride_v    = hdim_v;
        args.stride_bias = 0;
        args.stride_o    = stride_o;

        args.nhead_stride_q    = nhead_stride_q;
        args.nhead_stride_k    = static_cast<ck_tile::index_t>(page_block_size) * kHeadDim;
        args.nhead_stride_v    = static_cast<ck_tile::index_t>(page_block_size) * hdim_v;
        args.nhead_stride_bias = 0;
        args.nhead_stride_lse  = nhead_stride_lse;
        args.nhead_stride_o    = nhead_stride_o;

        args.batch_stride_q    = batch_stride_q;
        args.batch_stride_k    = static_cast<ck_tile::index_t>(nhead_k) * args.nhead_stride_k;
        args.batch_stride_v    = static_cast<ck_tile::index_t>(nhead_k) * args.nhead_stride_v;
        args.batch_stride_bias = 0;
        args.batch_stride_lse  = batch_stride_lse;
        args.batch_stride_o    = batch_stride_o;

        args.window_size_left  = window_left;
        args.window_size_right = window_right;
        args.sink_size         = sink_size;
        args.mask_type         = mask_type;
        args.min_seqlen_q      = 0;

        using Kernel        = PagedKernelFor<false, Mask, Sink, Lse, KPad>;
        auto [kargs, grids] = fmha_fwd_pagedkv_create_kargs_and_grids<Kernel>(args);
        LaunchDirect<Kernel>(kargs, stream, grids);
    }
    else
    {
        Buffer<Data> kb(k.size()), vb(v.size());
        kb.Upload(k);
        vb.Upload(v);

        fmha_fwd_args args{};
        args.q_ptr    = qb.ptr;
        args.k_ptr    = kb.ptr;
        args.v_ptr    = vb.ptr;
        args.bias_ptr = nullptr;
        args.lse_ptr  = Lse ? static_cast<void*>(lb.ptr) : nullptr;
        args.o_ptr    = ob.ptr;
        args.sink_ptr = option.sink_logit ? sink_logit_buf.ptr : nullptr;

        args.seqlen_q     = seqlen_q;
        args.seqlen_k     = seqlen_k;
        args.batch        = batch;
        args.max_seqlen_q = seqlen_q;
        args.hdim_q       = kHeadDim;
        args.hdim_v       = hdim_v;
        args.nhead_q      = nhead;
        args.nhead_k      = nhead_k;

        args.scale_s         = scale_s;
        args.logits_soft_cap = 0.0f;

        args.stride_q = stride_q;
        args.stride_k = kHeadDim;
        args.stride_v = hdim_v;
        args.stride_o = stride_o;

        args.nhead_stride_q   = nhead_stride_q;
        args.nhead_stride_k   = static_cast<ck_tile::index_t>(seqlen_k) * kHeadDim;
        args.nhead_stride_v   = static_cast<ck_tile::index_t>(seqlen_k) * hdim_v;
        args.nhead_stride_lse = nhead_stride_lse;
        args.nhead_stride_o   = nhead_stride_o;

        args.batch_stride_q   = batch_stride_q;
        args.batch_stride_k   = static_cast<ck_tile::index_t>(nhead_k) * args.nhead_stride_k;
        args.batch_stride_v   = static_cast<ck_tile::index_t>(nhead_k) * args.nhead_stride_v;
        args.batch_stride_lse = batch_stride_lse;
        args.batch_stride_o   = batch_stride_o;

        args.window_size_left  = window_left;
        args.window_size_right = window_right;
        args.sink_size         = sink_size;
        args.mask_type         = mask_type;

        using Kernel        = DenseKernelFor<false, Mask, Sink, Lse, KPad>;
        auto [kargs, grids] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
        LaunchDirect<Kernel>(kargs, stream, grids);
    }

    std::vector<Data> o_result(o.size());
    ob.Download(o_result);
    if constexpr(Lse)
        lb.Download(lse);

    FwdResult result;
    if(o_padded)
    {
        std::vector<Data> compact(static_cast<std::size_t>(batch) * nhead * seqlen_q * hdim_v);
        for(int bh = 0; bh < batch * nhead; ++bh)
            for(int r = 0; r < o_head_rows; ++r)
                for(int c = 0; c < o_row_elems; ++c)
                {
                    const Data x =
                        o_result[(static_cast<std::size_t>(bh) * o_head_rows + r) * o_row_elems +
                                 c];
                    if(r < seqlen_q && c < hdim_v)
                        compact[(static_cast<std::size_t>(bh) * seqlen_q + r) * hdim_v + c] = x;
                    else if(!std::isnan(ck_tile::type_convert<float>(x)))
                        result.o_padding_intact = false;
                }
        result.out = Decode(compact);
    }
    else
    {
        result.out = Decode(o_result);
    }
    if constexpr(Lse)
        result.lse = lse;
    return result;
}

// Group-mode (variable seqlen per batch) dense/paged launcher, fixed to a
// single head (nhead=1).
template <bool IsPaged, bool Mask = false>
FwdResult LaunchGroup(const std::vector<int>& seqlens_q,
                      const std::vector<int>& seqlens_k,
                      int hdim,
                      int page_block_size,
                      bool shuffle,
                      MaskKind mask_kind  = MaskKind::None,
                      int window          = 0,
                      bool key_length_ptr = false)
{
    if(hdim != kHeadDim)
        throw std::invalid_argument("harness only supports hdim=128 (fixed tile geometry)");
    if(seqlens_q.size() != seqlens_k.size())
        throw std::invalid_argument("seqlens_q/seqlens_k size mismatch");

    const int batch      = static_cast<int>(seqlens_q.size());
    constexpr int nhead  = 1;
    constexpr int hdim_v = kHeadDimV;

    std::vector<int> seqstart_q(static_cast<std::size_t>(batch) + 1, 0);
    std::vector<int> seqstart_k(static_cast<std::size_t>(batch) + 1, 0);
    for(int b = 0; b < batch; ++b)
    {
        seqstart_q[b + 1] = seqstart_q[b] + seqlens_q[b];
        seqstart_k[b + 1] = seqstart_k[b] + seqlens_k[b];
    }
    const int total_q      = seqstart_q[batch];
    const int total_k      = seqstart_k[batch];
    const int max_seqlen_q = *std::max_element(seqlens_q.begin(), seqlens_q.end());

    std::vector<Data> q(static_cast<std::size_t>(total_q) * kHeadDim);
    std::vector<Data> k(static_cast<std::size_t>(total_k) * kHeadDim);
    std::vector<Data> v(static_cast<std::size_t>(total_k) * hdim_v);
    for(int b = 0; b < batch; ++b)
    {
        const auto q_local = make_input(1, 1, seqlens_q[b], kHeadDim, b * 3 + 0);
        const auto k_local = make_input(1, 1, seqlens_k[b], kHeadDim, b * 3 + 1);
        const auto v_local = make_input(1, 1, seqlens_k[b], hdim_v, b * 3 + 2);
        std::copy(q_local.begin(),
                  q_local.end(),
                  q.begin() + static_cast<std::size_t>(seqstart_q[b]) * kHeadDim);
        std::copy(k_local.begin(),
                  k_local.end(),
                  k.begin() + static_cast<std::size_t>(seqstart_k[b]) * kHeadDim);
        std::copy(v_local.begin(),
                  v_local.end(),
                  v.begin() + static_cast<std::size_t>(seqstart_k[b]) * hdim_v);
    }
    std::vector<Data> o(static_cast<std::size_t>(total_q) * hdim_v,
                        ck_tile::type_convert<Data>(0.0f));

    const float scale_s = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    Buffer<Data> qb(q.size()), ob(o.size());
    qb.Upload(q);
    ob.Upload(o);
    std::vector<std::int32_t> seqstart_q32(seqstart_q.begin(), seqstart_q.end());
    std::vector<std::int32_t> seqstart_k32(seqstart_k.begin(), seqstart_k.end());
    Buffer<std::int32_t> seqstart_q_buf(seqstart_q32.size()), seqstart_k_buf(seqstart_k32.size());
    seqstart_q_buf.Upload(seqstart_q32);
    seqstart_k_buf.Upload(seqstart_k32);

    const ck_tile::index_t mask_type =
        static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT);
    const ck_tile::stream_config stream{nullptr, false, 0, 0, 1};

    if constexpr(IsPaged)
    {
        std::vector<int> pages_per_batch(static_cast<std::size_t>(batch));
        for(int b = 0; b < batch; ++b)
        {
            // Whole pages, NaN past the keys, and a spare page with key_length_ptr (see
            // LaunchBatch).
            pages_per_batch[b] =
                (seqlens_k[b] + page_block_size - 1) / page_block_size + (key_length_ptr ? 1 : 0);
        }
        const int max_pages_per_batch =
            *std::max_element(pages_per_batch.begin(), pages_per_batch.end());
        std::vector<int> page_row_start(static_cast<std::size_t>(batch) + 1, 0);
        for(int b = 0; b < batch; ++b)
            page_row_start[b + 1] = page_row_start[b] + pages_per_batch[b];
        const int total_pages = page_row_start[batch];

        const std::vector<std::int32_t> flat_table = [&] {
            if(shuffle)
                return make_shuffled_block_table(total_pages);
            std::vector<std::int32_t> identity(static_cast<std::size_t>(total_pages));
            std::iota(identity.begin(), identity.end(), 0);
            return identity;
        }();

        std::vector<std::int32_t> block_table(static_cast<std::size_t>(batch) * max_pages_per_batch,
                                              0);
        for(int b = 0; b < batch; ++b)
            for(int lp = 0; lp < pages_per_batch[b]; ++lp)
                block_table[static_cast<std::size_t>(b) * max_pages_per_batch + lp] =
                    flat_table[static_cast<std::size_t>(page_row_start[b]) + lp];

        const std::size_t page_elems_k = static_cast<std::size_t>(page_block_size) * kHeadDim;
        const std::size_t page_elems_v = static_cast<std::size_t>(page_block_size) * hdim_v;
        const Data slack = ck_tile::type_convert<Data>(std::numeric_limits<float>::quiet_NaN());
        std::vector<Data> k_phys(static_cast<std::size_t>(total_pages) * page_elems_k, slack);
        std::vector<Data> v_phys(static_cast<std::size_t>(total_pages) * page_elems_v, slack);

        for(int b = 0; b < batch; ++b)
            for(int lp = 0; lp < pages_per_batch[b]; ++lp)
            {
                const std::int32_t physical =
                    block_table[static_cast<std::size_t>(b) * max_pages_per_batch + lp];
                for(int row = 0; row < page_block_size; ++row)
                {
                    const int s = lp * page_block_size + row;
                    if(s >= seqlens_k[b])
                        break;
                    const std::size_t logical_k =
                        (static_cast<std::size_t>(seqstart_k[b]) + s) * kHeadDim;
                    const std::size_t logical_v =
                        (static_cast<std::size_t>(seqstart_k[b]) + s) * hdim_v;
                    std::copy(k.begin() + logical_k,
                              k.begin() + logical_k + kHeadDim,
                              k_phys.begin() + static_cast<std::size_t>(physical) * page_elems_k +
                                  static_cast<std::size_t>(row) * kHeadDim);
                    std::copy(v.begin() + logical_v,
                              v.begin() + logical_v + hdim_v,
                              v_phys.begin() + static_cast<std::size_t>(physical) * page_elems_v +
                                  static_cast<std::size_t>(row) * hdim_v);
                }
            }

        Buffer<Data> kb(k_phys.size()), vb(v_phys.size());
        kb.Upload(k_phys);
        vb.Upload(v_phys);
        Buffer<std::int32_t> table_buf(block_table.size());
        table_buf.Upload(block_table);
        // With key_length_ptr the kernel gets each batch's capacity through seqstart_k_ptr and
        // its key length through seqlen_k_ptr.
        std::vector<std::int32_t> capacity_start(static_cast<std::size_t>(batch) + 1, 0);
        for(int b = 0; b < batch; ++b)
            capacity_start[b + 1] = capacity_start[b] + pages_per_batch[b] * page_block_size;
        Buffer<std::int32_t> capacity_start_buf(capacity_start.size());
        capacity_start_buf.Upload(capacity_start);
        Buffer<std::int32_t> key_length_buf(static_cast<std::size_t>(batch));
        key_length_buf.Upload(std::vector<std::int32_t>(seqlens_k.begin(), seqlens_k.end()));

        fmha_fwd_pagedkv_args args{};
        args.q_ptr    = qb.ptr;
        args.k_ptr    = kb.ptr;
        args.v_ptr    = vb.ptr;
        args.bias_ptr = nullptr;
        args.lse_ptr  = nullptr;
        args.o_ptr    = ob.ptr;

        args.block_table_ptr          = table_buf.ptr;
        args.batch_stride_block_table = max_pages_per_batch;
        args.page_block_size          = page_block_size;
        args.is_gappy                 = false;
        args.cache_batch_idx          = nullptr;

        args.seqstart_q_ptr = seqstart_q_buf.ptr;
        args.seqstart_k_ptr = key_length_ptr ? capacity_start_buf.ptr : seqstart_k_buf.ptr;
        args.seqlen_k_ptr   = key_length_ptr ? key_length_buf.ptr : nullptr;
        args.sink_ptr       = nullptr;

        args.seqlen_q     = max_seqlen_q;
        args.seqlen_k     = key_length_ptr ? capacity_start[batch] : total_k;
        args.batch        = batch;
        args.max_seqlen_q = max_seqlen_q;
        args.hdim_q       = kHeadDim;
        args.hdim_v       = hdim_v;
        args.nhead_q      = nhead;
        args.nhead_k      = nhead;

        args.scale_s         = scale_s;
        args.scale_p         = 1.0f;
        args.scale_o         = 1.0f;
        args.logits_soft_cap = 0.0f;

        args.stride_q    = kHeadDim;
        args.stride_k    = kHeadDim;
        args.stride_v    = hdim_v;
        args.stride_bias = 0;
        args.stride_o    = hdim_v;

        args.nhead_stride_q    = static_cast<ck_tile::index_t>(total_q) * kHeadDim;
        args.nhead_stride_k    = static_cast<ck_tile::index_t>(page_block_size) * kHeadDim;
        args.nhead_stride_v    = static_cast<ck_tile::index_t>(page_block_size) * hdim_v;
        args.nhead_stride_bias = 0;
        args.nhead_stride_lse  = 0;
        args.nhead_stride_o    = static_cast<ck_tile::index_t>(total_q) * hdim_v;

        args.batch_stride_q    = 0; // unused in group mode (addressed via seqstart_q_ptr)
        args.batch_stride_k    = static_cast<ck_tile::index_t>(nhead) * args.nhead_stride_k;
        args.batch_stride_v    = static_cast<ck_tile::index_t>(nhead) * args.nhead_stride_v;
        args.batch_stride_bias = 0;
        args.batch_stride_lse  = 0;
        args.batch_stride_o    = 0;

        args.window_size_left  = WindowFor(mask_kind, window).first;
        args.window_size_right = WindowFor(mask_kind, window).second;
        args.sink_size         = 0;
        args.mask_type         = mask_type;
        args.min_seqlen_q      = 0;

        using Kernel        = PagedKernelFor<true, Mask, false, false>;
        auto [kargs, grids] = fmha_fwd_pagedkv_create_kargs_and_grids<Kernel>(args);
        LaunchDirect<Kernel>(kargs, stream, grids);
    }
    else
    {
        Buffer<Data> kb(k.size()), vb(v.size());
        kb.Upload(k);
        vb.Upload(v);

        fmha_fwd_args args{};
        args.q_ptr    = qb.ptr;
        args.k_ptr    = kb.ptr;
        args.v_ptr    = vb.ptr;
        args.bias_ptr = nullptr;
        args.lse_ptr  = nullptr;
        args.o_ptr    = ob.ptr;
        args.sink_ptr = nullptr;

        args.seqstart_q_ptr = seqstart_q_buf.ptr;
        args.seqstart_k_ptr = seqstart_k_buf.ptr;

        args.seqlen_q     = max_seqlen_q;
        args.seqlen_k     = total_k;
        args.batch        = batch;
        args.max_seqlen_q = max_seqlen_q;
        args.hdim_q       = kHeadDim;
        args.hdim_v       = hdim_v;
        args.nhead_q      = nhead;
        args.nhead_k      = nhead;

        args.scale_s         = scale_s;
        args.logits_soft_cap = 0.0f;

        args.stride_q = kHeadDim;
        args.stride_k = kHeadDim;
        args.stride_v = hdim_v;
        args.stride_o = hdim_v;

        args.nhead_stride_q   = static_cast<ck_tile::index_t>(total_q) * kHeadDim;
        args.nhead_stride_k   = static_cast<ck_tile::index_t>(total_k) * kHeadDim;
        args.nhead_stride_v   = static_cast<ck_tile::index_t>(total_k) * hdim_v;
        args.nhead_stride_lse = 0;
        args.nhead_stride_o   = static_cast<ck_tile::index_t>(total_q) * hdim_v;

        args.batch_stride_q   = 0;
        args.batch_stride_k   = 0;
        args.batch_stride_v   = 0;
        args.batch_stride_lse = 0;
        args.batch_stride_o   = 0;

        args.window_size_left  = WindowFor(mask_kind, window).first;
        args.window_size_right = WindowFor(mask_kind, window).second;
        args.sink_size         = 0;
        args.mask_type         = mask_type;

        using Kernel        = DenseKernelFor<true, Mask, false, false>;
        auto [kargs, grids] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
        LaunchDirect<Kernel>(kargs, stream, grids);
    }

    std::vector<Data> o_result(o.size());
    ob.Download(o_result);

    FwdResult result;
    result.out = Decode(o_result);
    return result;
}

FwdResult run_dense_tdm_sched(int batch,
                              int nhead,
                              int seqlen_q,
                              int seqlen_k,
                              int hdim,
                              MaskKind mask = MaskKind::None,
                              int window    = 0,
                              int sink      = 0)
{
    // LaunchBatch only wires sink_size into kargs under if constexpr(Mask), so
    // sink > 0 with mask == MaskKind::None would be silently dropped: the call
    // would compile, run, and test nothing. Fail loudly instead, so the next
    // caller gets an immediate error rather than a green but vacuous test.
    if(sink > 0 && mask == MaskKind::None)
        throw std::invalid_argument(
            "run_dense_tdm_sched: sink > 0 requires a mask (sink_size is only "
            "assigned under if constexpr(Mask) in LaunchBatch)");
    if(mask == MaskKind::None)
        return LaunchBatch<false, false, false, false>(
            batch, nhead, seqlen_q, seqlen_k, hdim, 0, false, mask, window, sink);
    if(sink > 0)
        return LaunchBatch<false, true, true, false>(
            batch, nhead, seqlen_q, seqlen_k, hdim, 0, false, mask, window, sink);
    return LaunchBatch<false, true, false, false>(
        batch, nhead, seqlen_q, seqlen_k, hdim, 0, false, mask, window, sink);
}

FwdResult run_paged_tdm_sched(int batch,
                              int nhead,
                              int seqlen_q,
                              int seqlen_k,
                              int hdim,
                              int page_block_size,
                              bool shuffle,
                              MaskKind mask = MaskKind::None,
                              int window    = 0,
                              int sink      = 0)
{
    // See run_dense_tdm_sched above: same vacuity trap, same guard.
    if(sink > 0 && mask == MaskKind::None)
        throw std::invalid_argument(
            "run_paged_tdm_sched: sink > 0 requires a mask (sink_size is only "
            "assigned under if constexpr(Mask) in LaunchBatch)");
    if(mask == MaskKind::None)
        return LaunchBatch<true, false, false, false>(
            batch, nhead, seqlen_q, seqlen_k, hdim, page_block_size, shuffle, mask, window, sink);
    if(sink > 0)
        return LaunchBatch<true, true, true, false>(
            batch, nhead, seqlen_q, seqlen_k, hdim, page_block_size, shuffle, mask, window, sink);
    return LaunchBatch<true, true, false, false>(
        batch, nhead, seqlen_q, seqlen_k, hdim, page_block_size, shuffle, mask, window, sink);
}

FwdResult run_dense_tdm_sched_group(const std::vector<int>& seqlens_q,
                                    const std::vector<int>& seqlens_k,
                                    int hdim)
{
    return LaunchGroup<false>(seqlens_q, seqlens_k, hdim, /*page_block_size=*/0, /*shuffle=*/false);
}

FwdResult run_paged_tdm_sched_group(const std::vector<int>& seqlens_q,
                                    const std::vector<int>& seqlens_k,
                                    int hdim,
                                    int page_block_size,
                                    bool shuffle)
{
    return LaunchGroup<true>(seqlens_q, seqlens_k, hdim, page_block_size, shuffle);
}

FwdResult run_dense_tdm_sched_with_lse(int batch, int nhead, int seqlen_q, int seqlen_k, int hdim)
{
    return LaunchBatch<false, false, false, true>(
        batch, nhead, seqlen_q, seqlen_k, hdim, 0, false, MaskKind::None, 0, 0);
}

FwdResult run_paged_tdm_sched_with_lse(
    int batch, int nhead, int seqlen_q, int seqlen_k, int hdim, int page_block_size, bool shuffle)
{
    return LaunchBatch<true, false, false, true>(
        batch, nhead, seqlen_q, seqlen_k, hdim, page_block_size, shuffle, MaskKind::None, 0, 0);
}

TEST(QrTdmSchedPagedHarness, ShuffledBlockTableIsNotIdentity)
{
    // A sample of page counts. The small ones (2, 3) are where a single fixed-seed shuffle
    // is most likely to be the identity.
    for(const int num_pages : {2, 3, 4, 6, 8, 12, 16})
    {
        SCOPED_TRACE(num_pages);
        const auto table = make_shuffled_block_table(num_pages);
        bool identity    = true;
        for(std::size_t i = 0; i < table.size(); ++i)
            identity &= (table[i] == static_cast<std::int32_t>(i));
        EXPECT_FALSE(identity) << "shuffled block table must not be the identity permutation";
    }
}

TEST(QrTdmSchedPaged, MatchesDenseForIdenticalLogicalContent)
{
    constexpr int batch    = 2;
    constexpr int nhead    = 4;
    constexpr int seqlen_q = 256;
    constexpr int seqlen_k = 1024;
    constexpr int hdim     = 128;

    for(const int page_block_size : {128, 256, 512})
    {
        SCOPED_TRACE(page_block_size);
        const auto dense = run_dense_tdm_sched(batch, nhead, seqlen_q, seqlen_k, hdim);
        const auto paged = run_paged_tdm_sched(
            batch, nhead, seqlen_q, seqlen_k, hdim, page_block_size, /*shuffle=*/true);
        AssertNotAllZero(dense.out, "dense.out");
        ASSERT_EQ(dense.out.size(), paged.out.size());
        for(std::size_t i = 0; i < dense.out.size(); ++i)
            ASSERT_EQ(dense.out[i], paged.out[i]) << "mismatch at element " << i;
    }
}

// Masking reads the window origin as a sequence row, which the page tracker must preserve.
TEST(QrTdmSchedPaged, CausalMaskMatchesDense)
{
    // seqlen_q == seqlen_k so the last query tile's causal range reaches all the
    // way to x_total under TOP_LEFT alignment (GetTileRangeAlongX: x_end = min(i_y
    // + YTile - 1 + x, x_total), and at i_y = seqlen_q - YTile this hits x_total
    // exactly when seqlen_q == seqlen_k). That forces every page to actually be
    // read, not just the first half -- otherwise seqlen_k's upper pages would be
    // populated but never touched by the kernel, making the paged-vs-dense
    // comparison weaker than it looks.
    constexpr int batch = 2, nhead = 4, seqlen_q = 1024, seqlen_k = 1024, hdim = 128;

    for(int page_block_size : {128, 256})
    {
        auto dense = run_dense_tdm_sched(batch, nhead, seqlen_q, seqlen_k, hdim, MaskKind::Causal);
        auto paged = run_paged_tdm_sched(batch,
                                         nhead,
                                         seqlen_q,
                                         seqlen_k,
                                         hdim,
                                         page_block_size,
                                         /*shuffle=*/true,
                                         MaskKind::Causal);

        AssertNotAllZero(dense.out, "dense.out");
        ASSERT_EQ(dense.out.size(), paged.out.size());
        for(size_t i = 0; i < dense.out.size(); ++i)
            ASSERT_EQ(dense.out[i], paged.out[i])
                << "page_block_size=" << page_block_size << " elem=" << i;
    }
}

TEST(QrTdmSchedPaged, SlidingWindowMaskMatchesDense)
{
    // seqlen_q == seqlen_k for the same reason as CausalMaskMatchesDense: with
    // window_right == 0 (both window values below), x_start/x_end are contiguous
    // across consecutive query tiles regardless of window size, so the union of
    // tiles read reaches x_total only once the last query tile's range does --
    // which requires seqlen_q == seqlen_k. Otherwise every page past seqlen_q
    // would be populated but never read by either kernel.
    constexpr int batch = 2, nhead = 4, seqlen_q = 2048, seqlen_k = 2048, hdim = 128;

    // A window shorter than a page exercises the case where kv_load_start lands
    // mid-page and the first tracker seek is not page-aligned.
    for(int window : {128, 384})
    {
        for(int page_block_size : {128, 256})
        {
            auto dense = run_dense_tdm_sched(
                batch, nhead, seqlen_q, seqlen_k, hdim, MaskKind::SlidingWindow, window);
            auto paged = run_paged_tdm_sched(batch,
                                             nhead,
                                             seqlen_q,
                                             seqlen_k,
                                             hdim,
                                             page_block_size,
                                             /*shuffle=*/true,
                                             MaskKind::SlidingWindow,
                                             window);

            AssertNotAllZero(dense.out, "dense.out");
            ASSERT_EQ(dense.out.size(), paged.out.size());
            for(size_t i = 0; i < dense.out.size(); ++i)
                ASSERT_EQ(dense.out[i], paged.out[i])
                    << "window=" << window << " page_block_size=" << page_block_size
                    << " elem=" << i;
        }
    }
}

// Sink is the only path that jumps the window an arbitrary distance, crossing
// several pages at once. K and V jump on different iterations (K two tiles
// ahead, V one), so both seek sites must be correct independently.
TEST(QrTdmSchedPaged, AttentionSinkMatchesDense)
{
    // seqlen_q == seqlen_k on purpose. Under MASK_FROM_TOP_LEFT a query tile
    // reads K only up to x_end = min(i_y + kM0, seqlen_k), so with a smaller
    // seqlen_q the mask caps the K range well below seqlen_k and most pages are
    // never read -- which would defeat the point of testing a paged walk.
    constexpr int batch = 2, nhead = 4, seqlen_q = 2048, seqlen_k = 2048, hdim = 128;

    // sink=128 gives num_sink_loop==1 (prologue jump site);
    // sink=256 gives num_sink_loop==2, the only case where K's main-loop jump
    // fires on the very first main-loop iteration
    // (i_total_loops == num_sink_loop - 2 == 0);
    // sink=384 gives num_sink_loop==3 (main-loop jump site, later iteration).
    for(int sink : {128, 256, 384})
    {
        for(int page_block_size : {128, 256})
        {
            auto dense = run_dense_tdm_sched(batch,
                                             nhead,
                                             seqlen_q,
                                             seqlen_k,
                                             hdim,
                                             MaskKind::SlidingWindow,
                                             /*window=*/512,
                                             sink);
            auto paged = run_paged_tdm_sched(batch,
                                             nhead,
                                             seqlen_q,
                                             seqlen_k,
                                             hdim,
                                             page_block_size,
                                             /*shuffle=*/true,
                                             MaskKind::SlidingWindow,
                                             /*window=*/512,
                                             sink);

            AssertNotAllZero(dense.out, "dense.out");
            ASSERT_EQ(dense.out.size(), paged.out.size());
            for(size_t i = 0; i < dense.out.size(); ++i)
                ASSERT_EQ(dense.out[i], paged.out[i])
                    << "sink=" << sink << " page_block_size=" << page_block_size << " elem=" << i;
        }
    }
}

// Group mode with identical logical content, so the run_*_group harness path
// is exercised as well.
TEST(QrTdmSchedPaged, GroupModeMatchesDenseForIdenticalLogicalContent)
{
    const std::vector<int> seqlens_q{64, 192, 128};
    const std::vector<int> seqlens_k{256, 512, 768};
    constexpr int hdim = 128;

    for(const int page_block_size : {128, 256})
    {
        SCOPED_TRACE(page_block_size);
        const auto dense = run_dense_tdm_sched_group(seqlens_q, seqlens_k, hdim);
        const auto paged = run_paged_tdm_sched_group(
            seqlens_q, seqlens_k, hdim, page_block_size, /*shuffle=*/true);
        AssertNotAllZero(dense.out, "dense.out");
        ASSERT_EQ(dense.out.size(), paged.out.size());
        for(std::size_t i = 0; i < dense.out.size(); ++i)
            ASSERT_EQ(dense.out[i], paged.out[i]) << "mismatch at element " << i;
    }
}

// Group mode: variable seqlen per batch via seqstart_k_ptr.
TEST(QrTdmSchedPaged, GroupModeMatchesDense)
{
    const std::vector<int> seqlens_q = {64, 300, 128, 512};
    const std::vector<int> seqlens_k = {256, 1024, 256, 768};

    for(int page_block_size : {128, 256})
    {
        SCOPED_TRACE(page_block_size);
        auto dense = run_dense_tdm_sched_group(seqlens_q, seqlens_k, /*hdim=*/128);
        auto paged = run_paged_tdm_sched_group(
            seqlens_q, seqlens_k, /*hdim=*/128, page_block_size, /*shuffle=*/true);

        AssertNotAllZero(dense.out, "dense.out");
        ASSERT_EQ(dense.out.size(), paged.out.size());
        for(size_t i = 0; i < dense.out.size(); ++i)
            ASSERT_EQ(dense.out[i], paged.out[i])
                << "page_block_size=" << page_block_size << " elem=" << i;
    }
}

void ExpectSameOutput(const FwdResult& dense, const FwdResult& paged, const std::string& what)
{
    AssertNotAllZero(dense.out, "dense.out");
    AssertAllFinite(paged.out, "paged.out");
    ASSERT_EQ(dense.out.size(), paged.out.size()) << what;
    for(std::size_t i = 0; i < dense.out.size(); ++i)
        ASSERT_EQ(dense.out[i], paged.out[i]) << what << " elem=" << i;
}

// seqlen_k is a multiple of neither the page nor kN0, so the last page is partial (a shorter
// last view) and so is the last tile. The rows after the keys are NaN in the pool.
TEST(QrTdmSchedPaged, PartialLastPageMatchesDense)
{
    constexpr int batch = 2, nhead = 2, hdim = 128;
    for(int seqlen : {1000, 37, 129})
        for(int page_block_size : {128, 256})
        {
            const std::string what =
                "seqlen=" + std::to_string(seqlen) + " page=" + std::to_string(page_block_size);
            ExpectSameOutput(
                run_dense_tdm_sched(batch, nhead, seqlen, seqlen, hdim),
                run_paged_tdm_sched(batch, nhead, seqlen, seqlen, hdim, page_block_size, true),
                what);
            ExpectSameOutput(
                run_dense_tdm_sched(batch, nhead, seqlen, seqlen, hdim, MaskKind::Causal),
                run_paged_tdm_sched(
                    batch, nhead, seqlen, seqlen, hdim, page_block_size, true, MaskKind::Causal),
                what + " causal");
        }
}

TEST(QrTdmSchedPaged, GroupModePartialLastPageMatchesDense)
{
    const std::vector<int> seqlens_q = {64, 300, 128, 1};
    const std::vector<int> seqlens_k = {300, 1000, 130, 37};
    for(int page_block_size : {128, 256})
        ExpectSameOutput(
            run_dense_tdm_sched_group(seqlens_q, seqlens_k, 128),
            run_paged_tdm_sched_group(seqlens_q, seqlens_k, 128, page_block_size, true),
            "page=" + std::to_string(page_block_size));
}

// The key length comes from seqlen_k_ptr while seqlen_k / seqstart_k_ptr only give the
// capacity of each batch's pages (one spare page, NaN-filled).
TEST(QrTdmSchedPaged, KeyLengthPointerMatchesDense)
{
    constexpr int batch = 3, nhead = 2, hdim = 128;
    for(int seqlen : {1024, 1000})
        for(int page_block_size : {128, 256})
        {
            const std::string what =
                "seqlen=" + std::to_string(seqlen) + " page=" + std::to_string(page_block_size);
            ExpectSameOutput(
                LaunchBatch<false, false, false, false>(
                    batch, nhead, seqlen, seqlen, hdim, 0, false, MaskKind::None, 0, 0),
                LaunchBatch<true, false, false, false>(batch,
                                                       nhead,
                                                       seqlen,
                                                       seqlen,
                                                       hdim,
                                                       page_block_size,
                                                       true,
                                                       MaskKind::None,
                                                       0,
                                                       0,
                                                       OLayout{},
                                                       BatchOptions{.key_length_ptr = true}),
                what);
            ExpectSameOutput(
                LaunchBatch<false, true, false, false>(
                    batch, nhead, seqlen, seqlen, hdim, 0, false, MaskKind::Causal, 0, 0),
                LaunchBatch<true, true, false, false>(batch,
                                                      nhead,
                                                      seqlen,
                                                      seqlen,
                                                      hdim,
                                                      page_block_size,
                                                      true,
                                                      MaskKind::Causal,
                                                      0,
                                                      0,
                                                      OLayout{},
                                                      BatchOptions{.key_length_ptr = true}),
                what + " causal");
        }
}

// Fewer K/V heads than query heads: the page pool is indexed by the K/V head.
TEST(QrTdmSchedPaged, GroupedQueryHeadsMatchDense)
{
    constexpr int batch = 2, nhead = 8, nhead_k = 2, seqlen = 1000, hdim = 128;
    const BatchOptions option{.nhead_k = nhead_k};
    for(int page_block_size : {128, 256})
    {
        const std::string what = "page=" + std::to_string(page_block_size);
        ExpectSameOutput(LaunchBatch<false, false, false, false>(batch,
                                                                 nhead,
                                                                 seqlen,
                                                                 seqlen,
                                                                 hdim,
                                                                 0,
                                                                 false,
                                                                 MaskKind::None,
                                                                 0,
                                                                 0,
                                                                 OLayout{},
                                                                 option),
                         LaunchBatch<true, false, false, false>(batch,
                                                                nhead,
                                                                seqlen,
                                                                seqlen,
                                                                hdim,
                                                                page_block_size,
                                                                true,
                                                                MaskKind::None,
                                                                0,
                                                                0,
                                                                OLayout{},
                                                                option),
                         what);
        ExpectSameOutput(LaunchBatch<false, true, false, false>(batch,
                                                                nhead,
                                                                seqlen,
                                                                seqlen,
                                                                hdim,
                                                                0,
                                                                false,
                                                                MaskKind::Causal,
                                                                0,
                                                                0,
                                                                OLayout{},
                                                                option),
                         LaunchBatch<true, true, false, false>(batch,
                                                               nhead,
                                                               seqlen,
                                                               seqlen,
                                                               hdim,
                                                               page_block_size,
                                                               true,
                                                               MaskKind::Causal,
                                                               0,
                                                               0,
                                                               OLayout{},
                                                               option),
                         what + " causal");
    }
}

// sink_ptr adds one virtual-sink term per query head to the softmax normalization.
TEST(QrTdmSchedPaged, VirtualSinkLogitMatchesDense)
{
    constexpr int batch = 2, nhead = 4, seqlen = 1024, hdim = 128, page_block_size = 128;
    const BatchOptions option{.sink_logit = true};
    const auto plain = run_dense_tdm_sched(batch, nhead, seqlen, seqlen, hdim);
    const auto dense = LaunchBatch<false, false, false, false>(
        batch, nhead, seqlen, seqlen, hdim, 0, false, MaskKind::None, 0, 0, OLayout{}, option);
    ASSERT_NE(plain.out, dense.out) << "the sink logit did not change the dense output";
    ExpectSameOutput(dense,
                     LaunchBatch<true, false, false, false>(batch,
                                                            nhead,
                                                            seqlen,
                                                            seqlen,
                                                            hdim,
                                                            page_block_size,
                                                            true,
                                                            MaskKind::None,
                                                            0,
                                                            0,
                                                            OLayout{},
                                                            option),
                     "no mask");
    ExpectSameOutput(LaunchBatch<false, true, false, false>(batch,
                                                            nhead,
                                                            seqlen,
                                                            seqlen,
                                                            hdim,
                                                            0,
                                                            false,
                                                            MaskKind::Causal,
                                                            0,
                                                            0,
                                                            OLayout{},
                                                            option),
                     LaunchBatch<true, true, false, false>(batch,
                                                           nhead,
                                                           seqlen,
                                                           seqlen,
                                                           hdim,
                                                           page_block_size,
                                                           true,
                                                           MaskKind::Causal,
                                                           0,
                                                           0,
                                                           OLayout{},
                                                           option),
                     "causal");
}

TEST(QrTdmSchedPaged, GroupModeSlidingWindowMatchesDense)
{
    const std::vector<int> seqlens = {300, 1000, 130, 512};
    for(int page_block_size : {128, 256})
        ExpectSameOutput(
            LaunchGroup<false, true>(seqlens, seqlens, 128, 0, false, MaskKind::SlidingWindow, 100),
            LaunchGroup<true, true>(
                seqlens, seqlens, 128, page_block_size, true, MaskKind::SlidingWindow, 100),
            "page=" + std::to_string(page_block_size));
}

TEST(QrTdmSchedPaged, GroupModeKeyLengthPointerMatchesDense)
{
    const std::vector<int> seqlens_q = {64, 300, 128, 200};
    const std::vector<int> seqlens_k = {256, 1000, 130, 512};
    for(int page_block_size : {128, 256})
    {
        const std::string what = "page=" + std::to_string(page_block_size);
        ExpectSameOutput(LaunchGroup<false>(seqlens_q, seqlens_k, 128, 0, false),
                         LaunchGroup<true>(seqlens_q,
                                           seqlens_k,
                                           128,
                                           page_block_size,
                                           true,
                                           MaskKind::None,
                                           0,
                                           /*key_length_ptr=*/true),
                         what);
        ExpectSameOutput(
            LaunchGroup<false, true>(seqlens_q, seqlens_k, 128, 0, false, MaskKind::Causal),
            LaunchGroup<true, true>(seqlens_q,
                                    seqlens_k,
                                    128,
                                    page_block_size,
                                    true,
                                    MaskKind::Causal,
                                    0,
                                    /*key_length_ptr=*/true),
            what + " causal");
    }
}

TEST(QrTdmSchedPaged, LseMatchesDenseForIdenticalLogicalContent)
{
    constexpr int batch    = 2;
    constexpr int nhead    = 2;
    constexpr int seqlen_q = 128;
    constexpr int seqlen_k = 512;
    constexpr int hdim     = 128;

    for(const int page_block_size : {128, 256})
    {
        SCOPED_TRACE(page_block_size);
        const auto dense = run_dense_tdm_sched_with_lse(batch, nhead, seqlen_q, seqlen_k, hdim);
        const auto paged = run_paged_tdm_sched_with_lse(
            batch, nhead, seqlen_q, seqlen_k, hdim, page_block_size, /*shuffle=*/true);
        AssertNotAllZero(dense.out, "dense.out");
        ASSERT_EQ(dense.out.size(), paged.out.size());
        for(std::size_t i = 0; i < dense.out.size(); ++i)
            ASSERT_EQ(dense.out[i], paged.out[i]) << "mismatch at element " << i;
        AssertAllFinite(dense.lse, "dense.lse");
        AssertNotAllZero(dense.lse, "dense.lse");
        ASSERT_EQ(dense.lse.size(), paged.lse.size());
        for(std::size_t i = 0; i < dense.lse.size(); ++i)
            ASSERT_EQ(dense.lse[i], paged.lse[i]) << "lse mismatch at element " << i;
    }
}

// LseMatchesDenseForIdenticalLogicalContent above only exercises the no-mask
// path (run_dense_tdm_sched_with_lse/run_paged_tdm_sched_with_lse take no mask
// argument). Masking changes which logits enter the softmax normalization --
// masked-out entries are excluded from the LSE sum -- so that test cannot
// prove paging leaves LSE untouched once a mask is active. Call LaunchBatch
// directly (Mask=true, Lse=true) to close that gap.
TEST(QrTdmSchedPaged, LseMatchesDenseUnderCausalMask)
{
    // seqlen_q == seqlen_k for the same reason as CausalMaskMatchesDense: the
    // last query tile's causal range must reach x_total under TOP_LEFT
    // alignment so every page is actually read, not just the first half.
    constexpr int batch = 2, nhead = 4, seqlen_q = 1024, seqlen_k = 1024, hdim = 128;

    for(int page_block_size : {128, 256})
    {
        SCOPED_TRACE(page_block_size);
        auto dense = LaunchBatch<false, true, false, true>(
            batch, nhead, seqlen_q, seqlen_k, hdim, 0, false, MaskKind::Causal, 0, 0);
        auto paged = LaunchBatch<true, true, false, true>(batch,
                                                          nhead,
                                                          seqlen_q,
                                                          seqlen_k,
                                                          hdim,
                                                          page_block_size,
                                                          /*shuffle=*/true,
                                                          MaskKind::Causal,
                                                          0,
                                                          0);

        AssertNotAllZero(dense.out, "dense.out");
        ASSERT_EQ(dense.out.size(), paged.out.size());
        for(size_t i = 0; i < dense.out.size(); ++i)
            ASSERT_EQ(dense.out[i], paged.out[i]) << "out elem " << i;

        AssertAllFinite(dense.lse, "dense.lse");
        AssertNotAllZero(dense.lse, "dense.lse");
        ASSERT_EQ(dense.lse.size(), paged.lse.size());
        for(size_t i = 0; i < dense.lse.size(); ++i)
            ASSERT_EQ(dense.lse[i], paged.lse[i]) << "lse elem " << i;
    }
}

// The O store must not write outside the logical rows: the last query tile is partial
// (seqlen_q % kM0 != 0) and every head is followed by NaN-filled spare rows. Covers the async
// LDS-to-global O store, which is taken for this aligned layout.
TEST(QrTdmSchedPaged, OutputStoreStaysInsideLogicalRows)
{
    constexpr int batch = 2, nhead = 3, seqlen_k = 512, hdim = 128, page_block_size = 128;

    for(const int seqlen_q : {100, 200, 256})
    {
        SCOPED_TRACE(seqlen_q);
        const auto compact = LaunchBatch<true, true, false, false>(batch,
                                                                   nhead,
                                                                   seqlen_q,
                                                                   seqlen_k,
                                                                   hdim,
                                                                   page_block_size,
                                                                   /*shuffle=*/true,
                                                                   MaskKind::Causal,
                                                                   0,
                                                                   0);
        const auto guarded =
            LaunchBatch<true, true, false, false>(batch,
                                                  nhead,
                                                  seqlen_q,
                                                  seqlen_k,
                                                  hdim,
                                                  page_block_size,
                                                  /*shuffle=*/true,
                                                  MaskKind::Causal,
                                                  0,
                                                  0,
                                                  OLayout{/*row_pad=*/0, /*spare_rows=*/128});
        AssertNotAllZero(compact.out, "compact.out");
        AssertAllFinite(guarded.out, "guarded.out");
        ASSERT_TRUE(guarded.o_padding_intact) << "a store reached the spare O rows";
        ASSERT_EQ(compact.out.size(), guarded.out.size());
        for(std::size_t i = 0; i < compact.out.size(); ++i)
            ASSERT_EQ(compact.out[i], guarded.out[i]) << "elem " << i;
    }
}

// A row stride that is not a multiple of 16 bytes cannot use the async O store; the kernel
// must fall back to the epilogue and still produce the same values without touching the pad.
TEST(QrTdmSchedPaged, UnalignedOutputStrideMatchesAlignedLayout)
{
    constexpr int batch = 2, nhead = 2, seqlen_q = 200, seqlen_k = 512, hdim = 128;
    constexpr int page_block_size = 128;

    const auto aligned = LaunchBatch<true, false, false, false>(batch,
                                                                nhead,
                                                                seqlen_q,
                                                                seqlen_k,
                                                                hdim,
                                                                page_block_size,
                                                                /*shuffle=*/true,
                                                                MaskKind::None,
                                                                0,
                                                                0);
    const auto unaligned =
        LaunchBatch<true, false, false, false>(batch,
                                               nhead,
                                               seqlen_q,
                                               seqlen_k,
                                               hdim,
                                               page_block_size,
                                               /*shuffle=*/true,
                                               MaskKind::None,
                                               0,
                                               0,
                                               OLayout{/*row_pad=*/4, /*spare_rows=*/128});
    AssertNotAllZero(aligned.out, "aligned.out");
    AssertAllFinite(unaligned.out, "unaligned.out");
    ASSERT_TRUE(unaligned.o_padding_intact) << "a store reached the O row pad or spare rows";
    ASSERT_EQ(aligned.out.size(), unaligned.out.size());
    for(std::size_t i = 0; i < aligned.out.size(); ++i)
        ASSERT_EQ(aligned.out[i], unaligned.out[i]) << "elem " << i;
}

// The dense baseline against the independent CPU reference, so that a bitwise
// dense == paged match cannot hide both sides being equally wrong.
TEST(QrTdmSchedPaged, DenseMatchesCpuReference)
{
    constexpr int batch    = 1;
    constexpr int nhead    = 1;
    constexpr int seqlen_q = 128;
    constexpr int seqlen_k = 128;
    constexpr int hdim     = 128;

    const auto q = make_input(batch, nhead, seqlen_q, hdim, 0);
    const auto k = make_input(batch, nhead, seqlen_k, hdim, 1);
    const auto v = make_input(batch, nhead, seqlen_k, hdim, 2);

    const auto dense = run_dense_tdm_sched(batch, nhead, seqlen_q, seqlen_k, hdim);

    const auto q_float = Decode(q);
    const auto k_float = Decode(k);
    const auto v_float = Decode(v);

    namespace reference = ck_tile::test::reference;
    // FloatView field order is {data, size, offset, head_stride, row_stride,
    // dim_stride}. Our buffers are row-major (batch, head, row, dim) with a
    // single batch/head here, so head_stride is unused (0) and row_stride is
    // the per-row element count (dim), with dim_stride = 1 for contiguous dims.
    auto view = [&](const std::vector<float>& values, int dim) {
        return reference::FloatView{
            values.data(), values.size(), 0, 0, static_cast<std::size_t>(dim), 1};
    };

    reference::Sequence sequence;
    sequence.q               = view(q_float, hdim);
    sequence.k               = view(k_float, hdim);
    sequence.v               = view(v_float, hdim);
    sequence.query_length    = seqlen_q;
    sequence.key_length      = seqlen_k;
    sequence.query_heads     = nhead;
    sequence.kv_heads        = nhead;
    sequence.query_dimension = hdim;
    sequence.value_dimension = hdim;
    sequence.score_scale     = 1.0f / std::sqrt(static_cast<float>(hdim));

    reference::Output output;
    output.o = reference::FloatView{
        dense.out.data(), dense.out.size(), 0, 0, static_cast<std::size_t>(hdim), 1};

    std::vector<reference::Sequence> sequences{sequence};
    std::vector<reference::Output> outputs{output};

    const auto expected = reference::Compute(sequences);
    const reference::AccuracyContract contract{7, 128};
    const auto metrics = reference::Compare(sequences, expected, outputs, {}, contract);
    EXPECT_TRUE(metrics.passed) << "max_abs_error=" << metrics.max_abs_error
                                << " min_row_cosine=" << metrics.min_row_cosine;
}

// Instances without key padding (kPadSeqLenK == false) still need the per-element mask on
// the tiles the causal diagonal crosses. Both kernels are checked against the CPU reference,
// which a paged == dense comparison alone would not catch if both skipped the mask.
TEST(QrTdmSchedPaged, CausalMaskWithoutKeyPaddingMatchesCpuReference)
{
    constexpr int batch = 1, nhead = 1, seqlen_q = 512, seqlen_k = 512, hdim = 128;
    constexpr int page_block_size = 128;

    const auto dense = LaunchBatch<false, true, false, false, false>(
        batch, nhead, seqlen_q, seqlen_k, hdim, 0, false, MaskKind::Causal, 0, 0);
    const auto paged = LaunchBatch<true, true, false, false, false>(
        batch, nhead, seqlen_q, seqlen_k, hdim, page_block_size, true, MaskKind::Causal, 0, 0);

    const auto q_float = Decode(make_input(batch, nhead, seqlen_q, hdim, 0));
    const auto k_float = Decode(make_input(batch, nhead, seqlen_k, hdim, 1));
    const auto v_float = Decode(make_input(batch, nhead, seqlen_k, hdim, 2));

    namespace reference = ck_tile::test::reference;
    auto view           = [&](const std::vector<float>& values) {
        return reference::FloatView{
            values.data(), values.size(), 0, 0, static_cast<std::size_t>(hdim), 1};
    };

    reference::Sequence sequence;
    sequence.q               = view(q_float);
    sequence.k               = view(k_float);
    sequence.v               = view(v_float);
    sequence.query_length    = seqlen_q;
    sequence.key_length      = seqlen_k;
    sequence.query_heads     = nhead;
    sequence.kv_heads        = nhead;
    sequence.query_dimension = hdim;
    sequence.value_dimension = hdim;
    sequence.score_scale     = 1.0f / std::sqrt(static_cast<float>(hdim));
    sequence.is_masked       = [](std::size_t q_row, std::size_t k_col) { return k_col > q_row; };

    const std::vector<reference::Sequence> sequences{sequence};
    const auto expected = reference::Compute(sequences);
    const reference::AccuracyContract contract{7, 128};
    for(const auto* result : {&dense, &paged})
    {
        std::vector<reference::Output> outputs(1);
        outputs[0].o       = view(result->out);
        const auto metrics = reference::Compare(sequences, expected, outputs, {}, contract);
        EXPECT_TRUE(metrics.passed)
            << (result == &paged ? "paged" : "dense") << " max_abs_error=" << metrics.max_abs_error
            << " min_row_cosine=" << metrics.min_row_cosine;
    }
    ASSERT_EQ(dense.out.size(), paged.out.size());
    for(std::size_t i = 0; i < dense.out.size(); ++i)
        ASSERT_EQ(dense.out[i], paged.out[i]) << "elem " << i;
}

} // namespace

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
