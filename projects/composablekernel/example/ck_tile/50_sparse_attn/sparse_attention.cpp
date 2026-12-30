// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "sparse_attention.h"
#include "sparse_attn_fwd.hpp"
#include "ck_tile/core.hpp"
#include "ck_tile/ops/sageattention/pipeline/tile_sageattn_traits.hpp"
#include "ck_tile/host/host_tensor.hpp"
#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/host/hip_check_error.hpp"
#include "ck_tile/host/stream_config.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <type_traits>
#include <cassert>
#include <initializer_list>
#include <iostream>

namespace {

ck_tile::index_t get_causal_type(mask_enum type)
{
    switch(type)
    {
    case mask_enum::mask_top_left: return 1;
    case mask_enum::mask_bottom_right: return 2;
    case mask_enum::no_mask:
    case mask_enum::window_generic: return 0;
    }
    return 0;
}

struct StrideInfo
{
    ck_tile::index_t stride_q, stride_k, stride_v, stride_o;
    ck_tile::index_t nhead_stride_q, nhead_stride_k, nhead_stride_v, nhead_stride_o;
    ck_tile::index_t batch_stride_q, batch_stride_k, batch_stride_v, batch_stride_o;
};

StrideInfo compute_strides(int nhead,
                           int nhead_k,
                           int seqlen_q,
                           int seqlen_k,
                           int hdim_q,
                           int hdim_v,
                           bool i_perm,
                           bool o_perm,
                           bool is_v_rowmajor)
{
    StrideInfo s{};
    const auto sq = static_cast<ck_tile::index_t>(seqlen_q);
    const auto sk = static_cast<ck_tile::index_t>(seqlen_k);

    s.stride_q = (i_perm ? hdim_q : nhead * hdim_q);
    s.stride_k = (i_perm ? hdim_q : nhead_k * hdim_q);
    s.stride_v =
        is_v_rowmajor ? (i_perm ? hdim_v : nhead_k * hdim_v) : (i_perm ? sk : nhead_k * sk);
    s.stride_o = (o_perm ? hdim_v : nhead * hdim_v);

    s.nhead_stride_q = (i_perm ? sq * hdim_q : hdim_q);
    s.nhead_stride_k = (i_perm ? sk * hdim_q : hdim_q);
    s.nhead_stride_v =
        is_v_rowmajor ? (i_perm ? sk * hdim_v : hdim_v) : (i_perm ? hdim_v * sk : sk);
    s.nhead_stride_o = (o_perm ? sq * hdim_v : hdim_v);

    s.batch_stride_q = (nhead * sq * hdim_q);
    s.batch_stride_k = (nhead_k * sk * hdim_q);
    s.batch_stride_v = (nhead_k * hdim_v * sk);
    s.batch_stride_o = (nhead * sq * hdim_v);
    return s;
}

template <typename TraitsT>
void fill_common_traits(TraitsT& traits,
                        int hdim_q,
                        int hdim_v,
                        const std::string& data_type,
                        bool is_v_rowmajor,
                        const mask_info& mask,
                        const sparse_attn_bias_args& bias,
                        float logits_soft_cap)
{
    traits.hdim_q              = hdim_q;
    traits.hdim_v              = hdim_v;
    traits.data_type           = data_type;
    traits.is_v_rowmajor       = is_v_rowmajor;
    traits.mask_type           = mask.type;
    traits.bias_type           = bias.type;
    traits.has_logits_soft_cap = (logits_soft_cap > 0.0f);
}

template <typename ArgsT>
void fill_common_args(ArgsT& args,
                      const ck_tile::DeviceMem& q_buf,
                      const ck_tile::DeviceMem& k_buf,
                      const ck_tile::DeviceMem& v_buf,
                      const ck_tile::DeviceMem& o_buf,
                      int batch,
                      int nhead,
                      int nhead_k,
                      int seqlen_q,
                      int seqlen_k,
                      int max_seqlen_q,
                      int hdim_q,
                      int hdim_v,
                      const StrideInfo& st,
                      const mask_info& mask,
                      float scale_s,
                      const sparse_attn_bias_args& bias,
                      float logits_soft_cap)
{
    args.q_ptr             = q_buf.GetDeviceBuffer();
    args.k_ptr             = k_buf.GetDeviceBuffer();
    args.v_ptr             = v_buf.GetDeviceBuffer();
    args.o_ptr             = o_buf.GetDeviceBuffer();
    args.batch             = batch;
    args.seqlen_q          = seqlen_q;
    args.seqlen_k          = seqlen_k;
    args.max_seqlen_q      = max_seqlen_q;
    args.hdim_q            = hdim_q;
    args.hdim_v            = hdim_v;
    args.nhead_q           = nhead;
    args.nhead_k           = nhead_k;
    args.scale_s           = scale_s;
    args.stride_q          = st.stride_q;
    args.stride_k          = st.stride_k;
    args.stride_v          = st.stride_v;
    args.stride_o          = st.stride_o;
    args.nhead_stride_q    = st.nhead_stride_q;
    args.nhead_stride_k    = st.nhead_stride_k;
    args.nhead_stride_v    = st.nhead_stride_v;
    args.nhead_stride_o    = st.nhead_stride_o;
    args.batch_stride_q    = st.batch_stride_q;
    args.batch_stride_k    = st.batch_stride_k;
    args.batch_stride_v    = st.batch_stride_v;
    args.batch_stride_o    = st.batch_stride_o;
    args.window_size_left  = mask.left;
    args.window_size_right = mask.right;
    args.mask_type         = static_cast<ck_tile::index_t>(mask.type);
    args.bias_ptr          = bias.ptr;
    args.stride_bias       = bias.stride_bias;
    args.nhead_stride_bias = bias.nhead_stride_bias;
    args.batch_stride_bias = bias.batch_stride_bias;
    args.logits_soft_cap   = logits_soft_cap;
}

// Per-channel global K mean km[batch, nhead_k, hdim] (fp32 accumulation in the element order of
// the host reference's compute_global_k_mean). Group mode averages each packed sequence.
template <typename DataType_>
std::vector<float> compute_k_mean(const ck_tile::HostTensor<DataType_>& TK,
                                  int batch,
                                  int nhead_k,
                                  int seqlen_k,
                                  int hdim_q,
                                  const StrideInfo& st,
                                  bool is_group_mode,
                                  const std::vector<int32_t>& seqstart_k_host)
{
    std::vector<float> km_host(static_cast<size_t>(batch) * nhead_k * hdim_q, 0.0f);
    const auto* k_data = TK.data();
    for(int b = 0; b < batch; ++b)
    {
        const int sk = is_group_mode ? (seqstart_k_host[b + 1] - seqstart_k_host[b]) : seqlen_k;
        const int64_t b_base = is_group_mode
                                   ? (static_cast<int64_t>(seqstart_k_host[b]) * st.stride_k)
                                   : (static_cast<int64_t>(b) * st.batch_stride_k);
        for(int h = 0; h < nhead_k; ++h)
            for(int d = 0; d < hdim_q; ++d)
            {
                float sum = 0.0f;
                for(int s = 0; s < sk; ++s)
                {
                    const int64_t off = b_base + static_cast<int64_t>(h) * st.nhead_stride_k +
                                        static_cast<int64_t>(s) * st.stride_k + d;
                    sum += ck_tile::type_convert<float>(k_data[off]);
                }
                km_host[(static_cast<size_t>(b) * nhead_k + h) * hdim_q + d] =
                    sk > 0 ? sum / static_cast<float>(sk) : 0.0f;
            }
    }
    return km_host;
}

// Runtime argument checks shared by the four entry points (asserts vanish in release builds).
bool check_heads(const char* tag, int nhead, int nhead_k)
{
    if(nhead_k > 0 && nhead > 0 && nhead % nhead_k == 0)
        return true;
    std::cerr << tag << " error: nhead=" << nhead
              << " must be a positive multiple of nhead_k=" << nhead_k << ".\n";
    return false;
}

bool check_bias(const char* tag, const sparse_attn_bias_args& bias)
{
    if(bias.type < 0 || bias.type > 2)
    {
        std::cerr << tag << " invalid bias.type=" << bias.type
                  << " (expected 0=no, 1=elementwise, 2=alibi).\n";
        return false;
    }
    if(bias.type != 0 && bias.ptr == nullptr)
    {
        std::cerr << tag << " error: bias.type=" << bias.type << " but bias.ptr==nullptr.\n";
        return false;
    }
    return true;
}

// Group mode: every table holds batch + 1 non-decreasing entries starting at 0.
bool check_group_tables(const char* tag,
                        int batch,
                        std::initializer_list<const std::vector<int32_t>*> tables)
{
    for(const auto* t : tables)
    {
        bool ok = batch > 0 && t->size() == static_cast<size_t>(batch) + 1 && t->front() == 0;
        for(size_t i = 1; ok && i < t->size(); ++i)
            ok = (*t)[i] >= (*t)[i - 1];
        if(!ok)
        {
            std::cerr << tag << " error: group mode needs batch + 1 = " << batch + 1
                      << " non-decreasing entries starting at 0 in every seqstart / block-offset "
                         "table.\n";
            return false;
        }
    }
    return true;
}

} // anonymous namespace

template <typename DataType_>
float jenga_sparse_attention(const ck_tile::HostTensor<DataType_>& TQ,
                             const ck_tile::HostTensor<DataType_>& TK,
                             const ck_tile::HostTensor<DataType_>& TV,
                             const ck_tile::HostTensor<uint8_t>& Tmask,
                             ck_tile::HostTensor<DataType_>& Y,
                             int batch,
                             int nhead,
                             int nhead_k,
                             int seqlen_q,
                             int seqlen_k,
                             int hdim_q,
                             int hdim_v,
                             bool i_perm,
                             bool o_perm,
                             bool is_v_rowmajor,
                             int max_seqlen_q,
                             int max_seqlen_k,
                             const ck_tile::stream_config& stream_config,
                             const std::string& mask_str,
                             const sparse_attn_bias_args& bias,
                             float scale_s_user,
                             float logits_soft_cap,
                             const std::vector<int32_t>& seqstart_q_host,
                             const std::vector<int32_t>& seqstart_k_host,
                             const std::vector<int32_t>& seqstart_q_block_host,
                             const std::vector<int32_t>& mask_batch_offsets)
{
    static_assert(std::is_same_v<DataType_, ck_tile::half_t> ||
                      std::is_same_v<DataType_, ck_tile::bf16_t>,
                  "Jenga sparse attention supports fp16/bf16 only.");

    const bool is_group_mode = !seqstart_q_host.empty();
    const char* tag          = is_group_mode ? "[jenga group]" : "[jenga]";

    const std::string data_type = std::is_same_v<DataType_, ck_tile::bf16_t> ? "bf16" : "fp16";

    if(!check_heads(tag, nhead, nhead_k) || !check_bias(tag, bias))
        return -1.0f;
    if(is_group_mode &&
       !check_group_tables(
           tag,
           batch,
           {&seqstart_q_host, &seqstart_k_host, &seqstart_q_block_host, &mask_batch_offsets}))
        return -1.0f;

    const int32_t total_q = is_group_mode ? seqstart_q_host.back() : seqlen_q;
    const int32_t total_k = is_group_mode ? seqstart_k_host.back() : seqlen_k;
    if(max_seqlen_q == 0)
        max_seqlen_q = total_q;
    if(max_seqlen_k == 0)
        max_seqlen_k = total_k;
    (void)max_seqlen_k;

    const float scale_s =
        (scale_s_user != 0.0f) ? scale_s_user : 1.0f / ck_tile::sqrt(static_cast<float>(hdim_q));
    mask_info mask = mask_info::decode(mask_str, total_q, total_k);
    auto st        = compute_strides(
        nhead, nhead_k, total_q, total_k, hdim_q, hdim_v, i_perm, o_perm, is_v_rowmajor);

    (void)hipGetLastError();
    ck_tile::DeviceMem q_buf(TQ.get_element_space_size_in_bytes());
    ck_tile::DeviceMem k_buf(TK.get_element_space_size_in_bytes());
    ck_tile::DeviceMem v_buf(TV.get_element_space_size_in_bytes());
    ck_tile::DeviceMem mask_buf(Tmask.get_element_space_size_in_bytes());
    ck_tile::DeviceMem o_buf(Y.get_element_space_size_in_bytes());
    o_buf.SetZero();

    q_buf.ToDevice(TQ.data());
    k_buf.ToDevice(TK.data());
    v_buf.ToDevice(TV.data());
    mask_buf.ToDevice(Tmask.data());

    ck_tile::DeviceMem seqstart_q_buf(is_group_mode ? seqstart_q_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_k_buf(is_group_mode ? seqstart_k_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_q_block_buf(
        is_group_mode ? seqstart_q_block_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem mask_batch_offsets_buf(
        is_group_mode ? mask_batch_offsets.size() * sizeof(int32_t) : 0);
    if(is_group_mode)
    {
        seqstart_q_buf.ToDevice(seqstart_q_host.data());
        seqstart_k_buf.ToDevice(seqstart_k_host.data());
        seqstart_q_block_buf.ToDevice(seqstart_q_block_host.data());
        mask_batch_offsets_buf.ToDevice(mask_batch_offsets.data());
    }

    fmha_jenga_fwd_traits fmha_traits;
    fill_common_traits(
        fmha_traits, hdim_q, hdim_v, data_type, is_v_rowmajor, mask, bias, logits_soft_cap);
    fmha_traits.is_group_mode = is_group_mode;

    fmha_jenga_fwd_args args;
    fill_common_args(args,
                     q_buf,
                     k_buf,
                     v_buf,
                     o_buf,
                     batch,
                     nhead,
                     nhead_k,
                     total_q,
                     total_k,
                     max_seqlen_q,
                     hdim_q,
                     hdim_v,
                     st,
                     mask,
                     scale_s,
                     bias,
                     logits_soft_cap);
    args.block_relation_onehot_ptr = mask_buf.GetDeviceBuffer();
    if(is_group_mode)
    {
        args.seqstart_q_ptr        = seqstart_q_buf.GetDeviceBuffer();
        args.seqstart_k_ptr        = seqstart_k_buf.GetDeviceBuffer();
        args.seqstart_q_block_ptr  = seqstart_q_block_buf.GetDeviceBuffer();
        args.mask_batch_offset_ptr = mask_batch_offsets_buf.GetDeviceBuffer();
    }

    float ave_time = fmha_jenga_fwd(fmha_traits, args, stream_config);
    if(ave_time < 0)
    {
        // Leave the caller's Y untouched: nothing was computed.
        std::cerr << tag << " ERROR: dispatch failed (returned " << ave_time
                  << "). mask_type=" << static_cast<int>(fmha_traits.mask_type)
                  << ", data_type=" << fmha_traits.data_type << std::endl;
        return ave_time;
    }

    HIP_CHECK_ERROR(hipStreamSynchronize(stream_config.stream_id_));
    o_buf.FromDevice(Y.data(), Y.get_element_space_size_in_bytes());
    return ave_time;
}

template <typename DataType_>
float vsa_sparse_attention(const ck_tile::HostTensor<DataType_>& TQ,
                           const ck_tile::HostTensor<DataType_>& TK,
                           const ck_tile::HostTensor<DataType_>& TV,
                           const ck_tile::HostTensor<int32_t>& TLUT,
                           const ck_tile::HostTensor<int32_t>& TVBN,
                           ck_tile::HostTensor<DataType_>& Y,
                           int batch,
                           int nhead,
                           int nhead_k,
                           int seqlen_q,
                           int seqlen_k,
                           int hdim_q,
                           int hdim_v,
                           bool i_perm,
                           bool o_perm,
                           bool is_v_rowmajor,
                           int max_seqlen_q,
                           int max_seqlen_k,
                           const ck_tile::stream_config& stream_config,
                           const std::string& mask_str,
                           const sparse_attn_bias_args& bias,
                           float scale_s_user,
                           float logits_soft_cap,
                           const std::vector<int32_t>& seqstart_q_host,
                           const std::vector<int32_t>& seqstart_k_host,
                           const std::vector<int32_t>& seqstart_q_block_host,
                           const std::vector<int32_t>& mask_batch_offsets)
{
    static_assert(std::is_same_v<DataType_, ck_tile::half_t> ||
                      std::is_same_v<DataType_, ck_tile::bf16_t>,
                  "VSA sparse attention supports fp16/bf16 only.");

    const bool is_group_mode = !seqstart_q_host.empty();
    const char* tag          = is_group_mode ? "[vsa group]" : "[vsa]";

    const std::string data_type = std::is_same_v<DataType_, ck_tile::bf16_t> ? "bf16" : "fp16";

    if(!check_heads(tag, nhead, nhead_k) || !check_bias(tag, bias))
        return -1.0f;
    if(is_group_mode &&
       !check_group_tables(
           tag,
           batch,
           {&seqstart_q_host, &seqstart_k_host, &seqstart_q_block_host, &mask_batch_offsets}))
        return -1.0f;

    const int32_t total_q = is_group_mode ? seqstart_q_host.back() : seqlen_q;
    const int32_t total_k = is_group_mode ? seqstart_k_host.back() : seqlen_k;
    if(max_seqlen_q == 0)
        max_seqlen_q = total_q;
    if(max_seqlen_k == 0)
        max_seqlen_k = total_k;
    (void)max_seqlen_k;

    const float scale_s =
        (scale_s_user != 0.0f) ? scale_s_user : 1.0f / ck_tile::sqrt(static_cast<float>(hdim_q));
    mask_info mask = mask_info::decode(mask_str, total_q, total_k);
    auto st        = compute_strides(
        nhead, nhead_k, total_q, total_k, hdim_q, hdim_v, i_perm, o_perm, is_v_rowmajor);

    (void)hipGetLastError();
    ck_tile::DeviceMem q_buf(TQ.get_element_space_size_in_bytes());
    ck_tile::DeviceMem k_buf(TK.get_element_space_size_in_bytes());
    ck_tile::DeviceMem v_buf(TV.get_element_space_size_in_bytes());
    ck_tile::DeviceMem lut_buf(TLUT.get_element_space_size_in_bytes());
    ck_tile::DeviceMem vbn_buf(TVBN.get_element_space_size_in_bytes());
    ck_tile::DeviceMem o_buf(Y.get_element_space_size_in_bytes());
    o_buf.SetZero();

    q_buf.ToDevice(TQ.data());
    k_buf.ToDevice(TK.data());
    v_buf.ToDevice(TV.data());
    lut_buf.ToDevice(TLUT.data());
    vbn_buf.ToDevice(TVBN.data());

    ck_tile::DeviceMem seqstart_q_buf(is_group_mode ? seqstart_q_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_k_buf(is_group_mode ? seqstart_k_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_q_block_buf(
        is_group_mode ? seqstart_q_block_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem mask_batch_offsets_buf(
        is_group_mode ? mask_batch_offsets.size() * sizeof(int32_t) : 0);
    if(is_group_mode)
    {
        seqstart_q_buf.ToDevice(seqstart_q_host.data());
        seqstart_k_buf.ToDevice(seqstart_k_host.data());
        seqstart_q_block_buf.ToDevice(seqstart_q_block_host.data());
        mask_batch_offsets_buf.ToDevice(mask_batch_offsets.data());
    }

    fmha_vsa_fwd_traits fmha_traits;
    fill_common_traits(
        fmha_traits, hdim_q, hdim_v, data_type, is_v_rowmajor, mask, bias, logits_soft_cap);
    fmha_traits.is_group_mode = is_group_mode;

    fmha_vsa_fwd_args args;
    fill_common_args(args,
                     q_buf,
                     k_buf,
                     v_buf,
                     o_buf,
                     batch,
                     nhead,
                     nhead_k,
                     total_q,
                     total_k,
                     max_seqlen_q,
                     hdim_q,
                     hdim_v,
                     st,
                     mask,
                     scale_s,
                     bias,
                     logits_soft_cap);
    args.lut_ptr             = lut_buf.GetDeviceBuffer();
    args.valid_block_num_ptr = vbn_buf.GetDeviceBuffer();
    if(is_group_mode)
    {
        args.seqstart_q_ptr        = seqstart_q_buf.GetDeviceBuffer();
        args.seqstart_k_ptr        = seqstart_k_buf.GetDeviceBuffer();
        args.seqstart_q_block_ptr  = seqstart_q_block_buf.GetDeviceBuffer();
        args.mask_batch_offset_ptr = mask_batch_offsets_buf.GetDeviceBuffer();
    }

    float ave_time = fmha_vsa_fwd(fmha_traits, args, stream_config);
    if(ave_time < 0)
    {
        // Leave the caller's Y untouched: nothing was computed.
        std::cerr << tag << " ERROR: dispatch failed (returned " << ave_time
                  << "). mask_type=" << static_cast<int>(fmha_traits.mask_type)
                  << ", data_type=" << fmha_traits.data_type << std::endl;
        return ave_time;
    }

    HIP_CHECK_ERROR(hipStreamSynchronize(stream_config.stream_id_));
    o_buf.FromDevice(Y.data(), Y.get_element_space_size_in_bytes());
    return ave_time;
}

template <typename DataType_>
float sparge_sparse_attention(const ck_tile::HostTensor<DataType_>& TQ,
                              const ck_tile::HostTensor<DataType_>& TK,
                              const ck_tile::HostTensor<DataType_>& TV,
                              ck_tile::HostTensor<DataType_>& Y,
                              int batch,
                              int nhead,
                              int nhead_k,
                              int seqlen_q,
                              int seqlen_k,
                              int hdim_q,
                              int hdim_v,
                              bool i_perm,
                              bool o_perm,
                              bool is_v_rowmajor,
                              const sparge_hyperparam_args& hp,
                              const std::string& mask_str,
                              bool attention_sink,
                              int block_size,
                              int max_seqlen_q,
                              int max_seqlen_k,
                              float* sparsity_out,
                              const ck_tile::stream_config& stream_config,
                              const sparse_attn_bias_args& bias,
                              float scale_s_user,
                              float logits_soft_cap,
                              const std::vector<int32_t>& seqstart_q_host,
                              const std::vector<int32_t>& seqstart_k_host,
                              const std::vector<int32_t>& seqstart_q_block_host,
                              const std::vector<int32_t>& seqstart_k_block_host,
                              const std::vector<int32_t>& mask_batch_offsets,
                              std::vector<int32_t>* out_lut,
                              std::vector<int32_t>* out_vbn)
{
    static_assert(std::is_same_v<DataType_, ck_tile::half_t> ||
                      std::is_same_v<DataType_, ck_tile::bf16_t>,
                  "SpargeAttention supports fp16/bf16 only.");

    const bool is_group_mode = !seqstart_q_host.empty();
    const char* tag          = is_group_mode ? "[sparge group]" : "[sparge]";

    if(hdim_q != 128 || hdim_v != 128 || block_size != 128)
    {
        std::cerr << tag << " only hdim=block_size=128 supported.\n";
        return -1.0f;
    }

    if(!check_heads(tag, nhead, nhead_k) || !check_bias(tag, bias))
        return -1.0f;
    if(is_group_mode && !check_group_tables(tag,
                                            batch,
                                            {&seqstart_q_host,
                                             &seqstart_k_host,
                                             &seqstart_q_block_host,
                                             &seqstart_k_block_host,
                                             &mask_batch_offsets}))
        return -1.0f;
    if((hp.cdfthreshd > 0.0f) == (hp.topk > 0.0f))
    {
        std::cerr << tag << " error: exactly one of hp.cdfthreshd / hp.topk must be > 0\n";
        return -1.0f;
    }
    if(!is_group_mode && hp.simthreshold_per_head_ptr != nullptr && hp.simthreshold <= 0.0f)
    {
        std::cerr << tag
                  << " warning: simthreshold_per_head_ptr set but scalar "
                     "hp.simthreshold <= 0 -> ptr ignored\n";
    }
    // Mask-prediction sort-buffer cap: codegen emits kMaxKBlocksPow2 variants up to 1024 blocks;
    // beyond that no variant exists, so reject here.
    int max_k_blocks = 0;
    {
        constexpr int kMaxKBlocks = 1024;
        if(is_group_mode)
        {
            for(int b = 0; b < batch; ++b)
            {
                const int seqlen_k_b     = seqstart_k_host[b + 1] - seqstart_k_host[b];
                const int num_k_blocks_b = (seqlen_k_b + block_size - 1) / block_size;
                max_k_blocks             = std::max(max_k_blocks, num_k_blocks_b);
                if(num_k_blocks_b > kMaxKBlocks)
                {
                    std::cerr << tag << " error: seqlen_k[" << b << "]=" << seqlen_k_b
                              << " (=" << num_k_blocks_b << " K-blocks @ block_size=" << block_size
                              << ") exceeds kMaxKBlocksPow2=" << kMaxKBlocks << " (max "
                              << kMaxKBlocks * block_size << " tokens per seq).\n";
                    return -1.0f;
                }
            }
        }
        else
        {
            const int num_k_blocks = (seqlen_k + block_size - 1) / block_size;
            if(num_k_blocks > kMaxKBlocks)
            {
                std::cerr << tag << " error: seqlen_k=" << seqlen_k << " (=" << num_k_blocks
                          << " K-blocks @ block_size=" << block_size
                          << ") exceeds kMaxKBlocksPow2=" << kMaxKBlocks << " (max "
                          << kMaxKBlocks * block_size << " tokens).\n";
                return -1.0f;
            }
        }
    }

    int32_t total_q_tokens = is_group_mode ? seqstart_q_host.back() : seqlen_q;
    int32_t total_k_tokens = is_group_mode ? seqstart_k_host.back() : seqlen_k;

    if(max_seqlen_q == 0)
        max_seqlen_q = total_q_tokens;
    if(max_seqlen_k == 0)
        max_seqlen_k = total_k_tokens;
    (void)max_seqlen_k;

    mask_info mask               = mask_info::decode(mask_str, total_q_tokens, total_k_tokens);
    ck_tile::index_t causal_type = get_causal_type(mask.type);
    const float scale_s =
        (scale_s_user != 0.0f) ? scale_s_user : 1.0f / ck_tile::sqrt(static_cast<float>(hdim_q));
    const std::string data_type = std::is_same_v<DataType_, ck_tile::bf16_t> ? "bf16" : "fp16";

    (void)hipGetLastError();
    ck_tile::DeviceMem q_buf(TQ.get_element_space_size_in_bytes());
    ck_tile::DeviceMem k_buf(TK.get_element_space_size_in_bytes());
    ck_tile::DeviceMem v_buf(TV.get_element_space_size_in_bytes());
    ck_tile::DeviceMem o_buf(Y.get_element_space_size_in_bytes());
    o_buf.SetZero();
    q_buf.ToDevice(TQ.data());
    k_buf.ToDevice(TK.data());
    v_buf.ToDevice(TV.data());

    ck_tile::DeviceMem seqstart_q_buf(is_group_mode ? seqstart_q_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_k_buf(is_group_mode ? seqstart_k_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_q_block_buf(
        is_group_mode ? seqstart_q_block_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_k_block_buf(
        is_group_mode ? seqstart_k_block_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem mask_batch_offsets_buf(
        is_group_mode ? mask_batch_offsets.size() * sizeof(int32_t) : 0);
    if(is_group_mode)
    {
        seqstart_q_buf.ToDevice(seqstart_q_host.data());
        seqstart_k_buf.ToDevice(seqstart_k_host.data());
        seqstart_q_block_buf.ToDevice(seqstart_q_block_host.data());
        seqstart_k_block_buf.ToDevice(seqstart_k_block_host.data());
        mask_batch_offsets_buf.ToDevice(mask_batch_offsets.data());
    }

    auto st = compute_strides(nhead,
                              nhead_k,
                              total_q_tokens,
                              total_k_tokens,
                              hdim_q,
                              hdim_v,
                              i_perm,
                              o_perm,
                              is_v_rowmajor);

    fmha_sparge_fwd_traits fmha_traits;
    fill_common_traits(
        fmha_traits, hdim_q, hdim_v, data_type, is_v_rowmajor, mask, bias, logits_soft_cap);
    fmha_traits.is_group_mode = is_group_mode;

    fmha_sparge_fwd_args args;
    // Group-mode seqlen convention (sparge): args.seqlen_q/k carry the PACKED TOTALS
    // (total_q_tokens/total_k_tokens), since the sparge codegen indexes the variable-length
    // group layout directly off seqlen_q/k and has no separate total_*_tokens field. This
    // DIFFERS from sparge_sage below, which puts MAX seqlen in seqlen_q/k and the totals in
    // args.total_q_tokens/total_k_tokens. Each entry is internally consistent with its own
    // codegen; the same-named field means different things, so do NOT unify one without the
    // other -- they must stay matched with their respective codegen.
    fill_common_args(args,
                     q_buf,
                     k_buf,
                     v_buf,
                     o_buf,
                     batch,
                     nhead,
                     nhead_k,
                     total_q_tokens,
                     total_k_tokens,
                     max_seqlen_q,
                     hdim_q,
                     hdim_v,
                     st,
                     mask,
                     scale_s,
                     bias,
                     logits_soft_cap);
    args.pp_block_size = block_size;
    args.max_k_blocks  = max_k_blocks;
    // smooth_k only matters to the K self-similarity gate here, so skip the host pass without it.
    ck_tile::DeviceMem km_buf;
    if(hp.smooth_k && hp.simthreshold > 0.0f)
    {
        const auto km_host = compute_k_mean(
            TK, batch, nhead_k, seqlen_k, hdim_q, st, is_group_mode, seqstart_k_host);
        km_buf.Realloc(km_host.size() * sizeof(float));
        km_buf.ToDevice(km_host.data());
        args.km_ptr = km_buf.GetDeviceBuffer();
    }
    args.causal_type    = causal_type;
    args.attention_sink = attention_sink;
    args.hp             = hp;
    args.sparsity_out   = sparsity_out;
    if(is_group_mode)
    {
        args.seqstart_q_ptr        = seqstart_q_buf.GetDeviceBuffer();
        args.seqstart_k_ptr        = seqstart_k_buf.GetDeviceBuffer();
        args.seqstart_q_block_ptr  = seqstart_q_block_buf.GetDeviceBuffer();
        args.seqstart_k_block_ptr  = seqstart_k_block_buf.GetDeviceBuffer();
        args.mask_batch_offset_ptr = mask_batch_offsets_buf.GetDeviceBuffer();
        args.total_q_blocks        = seqstart_q_block_host.back();
        args.total_k_blocks        = seqstart_k_block_host.back();
        args.total_qk_blocks       = mask_batch_offsets.back();
    }

    {
        const auto ws =
            is_group_mode
                ? compute_sparge_workspace_layout_group(
                      args, args.total_q_blocks, args.total_k_blocks, args.total_qk_blocks)
                : compute_sparge_workspace_layout(args);
        ck_tile::DeviceMem workspace(ws.total_bytes);
        workspace.SetZero();
        args.workspace_ptr = workspace.GetDeviceBuffer();

        float ave_time = fmha_sparge_fwd(fmha_traits, args, stream_config);
        if(ave_time < 0)
        {
            // Leave the caller's Y / out_lut / out_vbn untouched: nothing was computed.
            std::cerr << tag << " ERROR: dispatch failed (returned " << ave_time
                      << "). mask_type=" << static_cast<int>(fmha_traits.mask_type)
                      << ", data_type=" << fmha_traits.data_type << std::endl;
            return ave_time;
        }

        HIP_CHECK_ERROR(hipStreamSynchronize(stream_config.stream_id_));
        o_buf.FromDevice(Y.data(), Y.get_element_space_size_in_bytes());

        // Optionally hand back the device's LUT + valid-block counts (lut / vbn regions)
        // so validation can reference the kernel's actual selection.
        if(out_lut != nullptr)
        {
            out_lut->resize(ws.lut_bytes / sizeof(int32_t));
            HIP_CHECK_ERROR(
                hipMemcpy(out_lut->data(),
                          static_cast<const char*>(workspace.GetDeviceBuffer()) + ws.lut_off,
                          ws.lut_bytes,
                          hipMemcpyDeviceToHost));
        }
        if(out_vbn != nullptr)
        {
            out_vbn->resize(ws.vbn_bytes / sizeof(int32_t));
            HIP_CHECK_ERROR(
                hipMemcpy(out_vbn->data(),
                          static_cast<const char*>(workspace.GetDeviceBuffer()) + ws.vbn_off,
                          ws.vbn_bytes,
                          hipMemcpyDeviceToHost));
        }
        return ave_time;
    }
}

template <typename DataType_, typename VType_>
float sparge_sage_sparse_attention(const ck_tile::HostTensor<DataType_>& TQ,
                                   const ck_tile::HostTensor<DataType_>& TK,
                                   const ck_tile::HostTensor<VType_>& TV,
                                   const ck_tile::HostTensor<float>& TVdescale,
                                   ck_tile::HostTensor<DataType_>& Y,
                                   int batch,
                                   int nhead,
                                   int nhead_k,
                                   int seqlen_q,
                                   int seqlen_k,
                                   int hdim_q,
                                   int hdim_v,
                                   bool i_perm,
                                   bool o_perm,
                                   bool is_v_rowmajor,
                                   int max_seqlen_q,
                                   int max_seqlen_k,
                                   const ck_tile::stream_config& stream_config,
                                   const std::string& mask_str,
                                   const sparse_attn_bias_args& bias,
                                   float scale_s_user,
                                   float logits_soft_cap,
                                   const sparge_hyperparam_args& hp,
                                   int q_block_size,
                                   int k_block_size,
                                   bool attention_sink,
                                   const std::string& qscale,
                                   const std::string& data_type,
                                   const std::vector<int32_t>& seqstart_q_host,
                                   const std::vector<int32_t>& seqstart_k_host,
                                   const std::vector<int32_t>& seqstart_q_block_host,
                                   const std::vector<int32_t>& seqstart_k_block_host,
                                   const std::vector<int32_t>& mask_batch_offsets,
                                   std::vector<int32_t>* out_lut,
                                   std::vector<int32_t>* out_vbn)
{
    const bool is_group_mode = !seqstart_q_host.empty();
    const char* tag          = is_group_mode ? "[sparge_sage group]" : "[sparge_sage]";

    // data_type must name the instance family these tensor types belong to.
    const bool is_v_float = !std::is_same_v<VType_, ck_tile::fp8_t>;
    const std::string expected_data_type =
        is_v_float ? (std::is_same_v<DataType_, ck_tile::half_t> ? "i8fp16" : "i8bf16") : "";
    const bool data_type_ok =
        is_v_float ? (std::is_same_v<VType_, DataType_> && data_type == expected_data_type)
                   : (std::is_same_v<DataType_, ck_tile::bf16_t> &&
                      (data_type == "i8fp8bf16" || data_type == "fp8bf16"));
    if(!data_type_ok)
    {
        std::cerr << tag << " data_type=" << data_type
                  << " does not match the Q/K and V tensor types (FP8 V needs bf16 Q/K and "
                     "i8fp8bf16 | fp8bf16; float V needs V in the Q/K type and i8bf16 | i8fp16).\n";
        return -1.0f;
    }

    if(hdim_q != 128 || hdim_v != 128)
    {
        std::cerr << tag << " only hdim=128 supported.\n";
        return -1.0f;
    }
    // Routing geometry: K blocks of 64 tokens; Q blocks of 128 tokens (official SpargeAttn) or 256.
    if(k_block_size != kSpargeSageKBlockSize ||
       (q_block_size != kSpargeSageQTileSize && q_block_size != 2 * kSpargeSageQTileSize))
    {
        std::cerr << tag << " unsupported block sizes: q_block_size=" << q_block_size
                  << " (supported: " << kSpargeSageQTileSize << ", " << 2 * kSpargeSageQTileSize
                  << "), k_block_size=" << k_block_size << " (supported: " << kSpargeSageKBlockSize
                  << ").\n";
        return -1.0f;
    }
    if(q_block_size != kSpargeSageQTileSize && hp.simthreshold > 0.0f)
    {
        std::cerr << tag << " q_block_size=" << q_block_size
                  << " requires the cosine-similarity gate off: the block means are merged from "
                     "128-token means, the block self-similarity cannot be. Pass simthreshold <= "
                     "0 (got "
                  << hp.simthreshold << ").\n";
        return -1.0f;
    }

    if(!check_heads(tag, nhead, nhead_k) || !check_bias(tag, bias))
        return -1.0f;
    if(!is_v_rowmajor)
    {
        std::cerr << tag << " only row-major V is supported.\n";
        return -1.0f;
    }
    if((hp.cdfthreshd > 0.0f) == (hp.topk > 0.0f))
    {
        std::cerr << tag << " error: exactly one of hp.cdfthreshd / hp.topk must be > 0\n";
        return -1.0f;
    }
    if(is_group_mode)
    {
        // The packed block tables must count routing blocks of the requested sizes.
        const size_t nb = static_cast<size_t>(batch);
        bool tables_ok  = check_group_tables(tag,
                                            batch,
                                             {&seqstart_q_host,
                                              &seqstart_k_host,
                                              &seqstart_q_block_host,
                                              &seqstart_k_block_host,
                                              &mask_batch_offsets});
        for(size_t b = 0; tables_ok && b < nb; ++b)
        {
            const int qb =
                (seqstart_q_host[b + 1] - seqstart_q_host[b] + q_block_size - 1) / q_block_size;
            const int kb =
                (seqstart_k_host[b + 1] - seqstart_k_host[b] + k_block_size - 1) / k_block_size;
            tables_ok = seqstart_q_block_host[b + 1] - seqstart_q_block_host[b] == qb &&
                        seqstart_k_block_host[b + 1] - seqstart_k_block_host[b] == kb &&
                        mask_batch_offsets[b + 1] - mask_batch_offsets[b] == qb * kb;
        }
        if(!tables_ok)
        {
            std::cerr << tag << " block tables do not match q_block_size=" << q_block_size
                      << " / k_block_size=" << k_block_size
                      << " (expected ceil(seqlen / block_size) blocks per sequence).\n";
            return -1.0f;
        }
    }
    if(!is_group_mode && hp.simthreshold_per_head_ptr != nullptr && hp.simthreshold <= 0.0f)
    {
        std::cerr << tag
                  << " warning: simthreshold_per_head_ptr set but scalar "
                     "hp.simthreshold <= 0 -> ptr ignored\n";
    }

    int32_t total_q_tokens = is_group_mode ? seqstart_q_host.back() : seqlen_q;
    int32_t total_k_tokens = is_group_mode ? seqstart_k_host.back() : seqlen_k;

    // Group mode sizes the grid, the sort capacity and the mask LDS from the longest sequence, read
    // off the seqstart tables so a caller-supplied seqlen / max_seqlen cannot undersize them.
    if(is_group_mode)
    {
        seqlen_q = 0;
        seqlen_k = 0;
        for(int b = 0; b < batch; ++b)
        {
            seqlen_q = std::max(seqlen_q, seqstart_q_host[b + 1] - seqstart_q_host[b]);
            seqlen_k = std::max(seqlen_k, seqstart_k_host[b + 1] - seqstart_k_host[b]);
        }
    }
    (void)max_seqlen_q;
    (void)max_seqlen_k;

    mask_info mask = mask_info::decode(mask_str, total_q_tokens, total_k_tokens);
    if(mask.type == mask_enum::window_generic)
    {
        std::cerr << tag << " generic window masks (g:l,r) are not supported; use t / b.\n";
        return -1.0f;
    }
    ck_tile::index_t causal_type = get_causal_type(mask.type);
    const float scale_s =
        (scale_s_user != 0.0f) ? scale_s_user : 1.0f / ck_tile::sqrt(static_cast<float>(hdim_q));

    (void)hipGetLastError();
    ck_tile::DeviceMem q_buf(TQ.get_element_space_size_in_bytes());
    ck_tile::DeviceMem k_buf(TK.get_element_space_size_in_bytes());
    ck_tile::DeviceMem v_buf(TV.get_element_space_size_in_bytes());
    ck_tile::DeviceMem o_buf(Y.get_element_space_size_in_bytes());
    ck_tile::DeviceMem vdescale_buf(TVdescale.get_element_space_size_in_bytes());
    o_buf.SetZero();
    q_buf.ToDevice(TQ.data());
    k_buf.ToDevice(TK.data());
    v_buf.ToDevice(TV.data());
    vdescale_buf.ToDevice(TVdescale.data());

    ck_tile::DeviceMem seqstart_q_buf(is_group_mode ? seqstart_q_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_k_buf(is_group_mode ? seqstart_k_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_q_block_buf(
        is_group_mode ? seqstart_q_block_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem seqstart_k_block_buf(
        is_group_mode ? seqstart_k_block_host.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem mask_batch_offsets_buf(
        is_group_mode ? mask_batch_offsets.size() * sizeof(int32_t) : 0);
    if(is_group_mode)
    {
        seqstart_q_buf.ToDevice(seqstart_q_host.data());
        seqstart_k_buf.ToDevice(seqstart_k_host.data());
        seqstart_q_block_buf.ToDevice(seqstart_q_block_host.data());
        seqstart_k_block_buf.ToDevice(seqstart_k_block_host.data());
        mask_batch_offsets_buf.ToDevice(mask_batch_offsets.data());
    }

    // Strides over the packed token totals (group) or per-seq dims (batch).
    auto st = compute_strides(nhead,
                              nhead_k,
                              total_q_tokens,
                              total_k_tokens,
                              hdim_q,
                              hdim_v,
                              i_perm,
                              o_perm,
                              is_v_rowmajor);

    fmha_sparge_sage_fwd_args args;
    // Group-mode seqlen convention (sparge_sage): args.seqlen_q/k carry the MAX seqlen
    // (sizes mask smem + grid m-tiles); per-batch lengths live in seqstart, and the PACKED
    // TOTALS are stored separately in args.total_q_tokens/total_k_tokens (set below). This
    // DIFFERS from plain sparge above, which packs the totals directly into seqlen_q/k and
    // has no total_*_tokens field. The same-named seqlen_q/k field thus means different
    // things between the two entries; keep each matched with its respective codegen and do
    // NOT unify one side in isolation.
    fill_common_args(args,
                     q_buf,
                     k_buf,
                     v_buf,
                     o_buf,
                     batch,
                     nhead,
                     nhead_k,
                     seqlen_q,
                     seqlen_k,
                     seqlen_q,
                     hdim_q,
                     hdim_v,
                     st,
                     mask,
                     scale_s,
                     bias,
                     logits_soft_cap);
    args.v_descale_ptr = vdescale_buf.GetDeviceBuffer();
    args.q_block_size  = q_block_size;
    args.k_block_size  = k_block_size;
    args.causal_type   = causal_type;
    // qscale -> per-token-group quant granularity. Pin the host literals below to
    // TileSageAttnTraits so a trait change can't silently desync the descale stride.
    {
        using QSE = ck_tile::BlockSageAttentionQuantScaleEnum;
        static_assert(
            ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERWARP>::
                        kBlockScaleSizeQ == 32 &&
                ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERWARP>::
                        kBlockScaleSizeK == 64 &&
                ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERTHREAD>::
                        kBlockScaleSizeQ == 4 &&
                ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERTHREAD>::
                        kBlockScaleSizeK == 16 &&
                ck_tile::TileSageAttnTraits<false, false, false, false, QSE::BLOCKSCALE>::
                        kBlockScaleSizeQ == 128 &&
                ck_tile::TileSageAttnTraits<false, false, false, false, QSE::BLOCKSCALE>::
                        kBlockScaleSizeK == 128 &&
                ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERTENSOR>::
                        kBlockScaleSizeQ == 128 &&
                ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERTENSOR>::
                        kBlockScaleSizeK == 128,
            "host block_scale_size literals must match TileSageAttnTraits::kBlockScaleSizeQ/K");
        // Guard the workspace's Q scales-per-block (spb = q_block_size / block_scale_size_q, see
        // compute_sparge_sage_workspace_layout_group): the Q scale group must fit the 128-token Q
        // tile, else integer division collapses spb to 0. The K group is capped at k_block_size
        // below, so it needs no such guard.
        static_assert(ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERWARP>::
                                  kBlockScaleSizeQ <= kSpargeSageQTileSize &&
                          ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERTHREAD>::
                                  kBlockScaleSizeQ <= kSpargeSageQTileSize &&
                          ck_tile::TileSageAttnTraits<false, false, false, false, QSE::BLOCKSCALE>::
                                  kBlockScaleSizeQ <= kSpargeSageQTileSize &&
                          ck_tile::TileSageAttnTraits<false, false, false, false, QSE::PERTENSOR>::
                                  kBlockScaleSizeQ <= kSpargeSageQTileSize,
                      "block_scale_size_q must be <= the Q tile (128) or workspace "
                      "scales-per-block (spb) collapses to 0");
    }
    // Q/K tokens-per-scale come from TileSageAttnTraits (the single source of truth shared with
    // sageattn and the sparge_sage kernels); the string -> enum switch is the only host mapping.
    // The K group never spans two K routing blocks, so it is capped at k_block_size (BLOCKSCALE:
    // one scale per 64-token K block, as in official SpargeAttn). PERTENSOR uses one global
    // per-(b,h) scale but is sized like BLOCKSCALE so the workspace still covers the single scale
    // the global-absmax quant writes.
    {
        using QSE                  = ck_tile::BlockSageAttentionQuantScaleEnum;
        const auto set_scale_sizes = [&](auto qse_const) {
            using Tr = ck_tile::TileSageAttnTraits<false, false, false, false, qse_const.value>;
            args.block_scale_size_q = Tr::kBlockScaleSizeQ;
            args.block_scale_size_k =
                std::min<ck_tile::index_t>(Tr::kBlockScaleSizeK, k_block_size);
        };
        if(qscale == "perthread")
            set_scale_sizes(std::integral_constant<QSE, QSE::PERTHREAD>{});
        else if(qscale == "perblock")
            set_scale_sizes(std::integral_constant<QSE, QSE::BLOCKSCALE>{});
        else if(qscale == "pertensor")
            set_scale_sizes(std::integral_constant<QSE, QSE::PERTENSOR>{});
        else // perwarp (default)
            set_scale_sizes(std::integral_constant<QSE, QSE::PERWARP>{});
    }
    args.nhead_stride_v_descale = hdim_v;
    args.batch_stride_v_descale = nhead_k * hdim_v;
    args.hp                     = hp;
    args.attention_sink         = attention_sink;

    if(is_group_mode)
    {
        args.seqstart_q_ptr        = seqstart_q_buf.GetDeviceBuffer();
        args.seqstart_k_ptr        = seqstart_k_buf.GetDeviceBuffer();
        args.seqstart_q_block_ptr  = seqstart_q_block_buf.GetDeviceBuffer();
        args.seqstart_k_block_ptr  = seqstart_k_block_buf.GetDeviceBuffer();
        args.mask_batch_offset_ptr = mask_batch_offsets_buf.GetDeviceBuffer();
        args.total_q_blocks        = seqstart_q_block_host.back();
        args.total_k_blocks        = seqstart_k_block_host.back();
        args.total_qk_blocks       = mask_batch_offsets.back();
        // Packed token totals kept separate from seqlen_q/k (which hold MAX, see above): the
        // sparge_sage codegen reads variable-length group data off total_*_tokens, unlike plain
        // sparge which overloads seqlen_q/k for the totals. Must stay matched with the codegen.
        args.total_q_tokens = total_q_tokens;
        args.total_k_tokens = total_k_tokens;
    }

    // smooth_k: per-channel global K-mean km = k.mean(dim=-2) per (b, head_k, channel), fed to
    // BOTH device and reference K quant. Q is never centered. Disabled -> km_ptr nullptr.
    ck_tile::DeviceMem km_buf;
    args.km_ptr = nullptr;
    if(hp.smooth_k)
    {
        const auto km_host = compute_k_mean(
            TK, batch, nhead_k, seqlen_k, hdim_q, st, is_group_mode, seqstart_k_host);
        km_buf.Realloc(km_host.size() * sizeof(float));
        km_buf.ToDevice(km_host.data());
        args.km_ptr = km_buf.GetDeviceBuffer();
    }

    const auto ws = is_group_mode ? compute_sparge_sage_workspace_layout_group(args)
                                  : compute_sparge_sage_workspace_layout(args);
    ck_tile::DeviceMem workspace(ws.total_bytes);
    workspace.SetZero();
    args.workspace_ptr = workspace.GetDeviceBuffer();

    // sparge_sage's traits struct differs from the shared fmha_jenga_fwd_traits used by
    // fill_common_traits (it carries qscale/has_mask, not is_v_rowmajor/mask_type), so it
    // is populated explicitly here.
    fmha_sparge_sage_fwd_traits traits;
    traits.hdim_q        = hdim_q;
    traits.hdim_v        = hdim_v;
    traits.data_type     = data_type; // "i8fp8bf16" (INT8 Q/K) or "fp8bf16" (FP8 Q/K)
    traits.qscale        = qscale;
    traits.is_group_mode = is_group_mode;
    traits.has_mask      = (causal_type != 0);
    traits.bias_type     = bias.type;

    float ave_time = fmha_sparge_sage_fwd(traits, args, stream_config);
    if(ave_time < 0)
    {
        // Leave the caller's Y / out_lut / out_vbn untouched: nothing was computed.
        std::cerr << tag << " ERROR: dispatch failed (returned " << ave_time
                  << "). mask_type=" << static_cast<int>(traits.has_mask)
                  << ", data_type=" << traits.data_type << std::endl;
        return ave_time;
    }

    HIP_CHECK_ERROR(hipStreamSynchronize(stream_config.stream_id_));
    o_buf.FromDevice(Y.data(), Y.get_element_space_size_in_bytes());

    // Optionally hand back the device's LUT + valid-block counts (base.lut / base.vbn regions)
    // so validation can reference the kernel's actual selection.
    if(out_lut != nullptr)
    {
        out_lut->resize(ws.base.lut_bytes / sizeof(int32_t));
        HIP_CHECK_ERROR(
            hipMemcpy(out_lut->data(),
                      static_cast<const char*>(workspace.GetDeviceBuffer()) + ws.base.lut_off,
                      ws.base.lut_bytes,
                      hipMemcpyDeviceToHost));
    }
    if(out_vbn != nullptr)
    {
        out_vbn->resize(ws.base.vbn_bytes / sizeof(int32_t));
        HIP_CHECK_ERROR(
            hipMemcpy(out_vbn->data(),
                      static_cast<const char*>(workspace.GetDeviceBuffer()) + ws.base.vbn_off,
                      ws.base.vbn_bytes,
                      hipMemcpyDeviceToHost));
    }
    return ave_time;
}

#define INSTANTIATE_SPARGE_SAGE(T, V)                                                    \
    template float sparge_sage_sparse_attention<T, V>(const ck_tile::HostTensor<T>&,     \
                                                      const ck_tile::HostTensor<T>&,     \
                                                      const ck_tile::HostTensor<V>&,     \
                                                      const ck_tile::HostTensor<float>&, \
                                                      ck_tile::HostTensor<T>&,           \
                                                      int,                               \
                                                      int,                               \
                                                      int,                               \
                                                      int,                               \
                                                      int,                               \
                                                      int,                               \
                                                      int,                               \
                                                      bool,                              \
                                                      bool,                              \
                                                      bool,                              \
                                                      int,                               \
                                                      int,                               \
                                                      const ck_tile::stream_config&,     \
                                                      const std::string&,                \
                                                      const sparse_attn_bias_args&,      \
                                                      float,                             \
                                                      float,                             \
                                                      const sparge_hyperparam_args&,     \
                                                      int,                               \
                                                      int,                               \
                                                      bool,                              \
                                                      const std::string&,                \
                                                      const std::string&,                \
                                                      const std::vector<int32_t>&,       \
                                                      const std::vector<int32_t>&,       \
                                                      const std::vector<int32_t>&,       \
                                                      const std::vector<int32_t>&,       \
                                                      const std::vector<int32_t>&,       \
                                                      std::vector<int32_t>*,             \
                                                      std::vector<int32_t>*)

#define INSTANTIATE_JENGA(T)                                                      \
    template float jenga_sparse_attention<T>(const ck_tile::HostTensor<T>&,       \
                                             const ck_tile::HostTensor<T>&,       \
                                             const ck_tile::HostTensor<T>&,       \
                                             const ck_tile::HostTensor<uint8_t>&, \
                                             ck_tile::HostTensor<T>&,             \
                                             int,                                 \
                                             int,                                 \
                                             int,                                 \
                                             int,                                 \
                                             int,                                 \
                                             int,                                 \
                                             int,                                 \
                                             bool,                                \
                                             bool,                                \
                                             bool,                                \
                                             int,                                 \
                                             int,                                 \
                                             const ck_tile::stream_config&,       \
                                             const std::string&,                  \
                                             const sparse_attn_bias_args&,        \
                                             float,                               \
                                             float,                               \
                                             const std::vector<int32_t>&,         \
                                             const std::vector<int32_t>&,         \
                                             const std::vector<int32_t>&,         \
                                             const std::vector<int32_t>&)

#define INSTANTIATE_VSA(T)                                                      \
    template float vsa_sparse_attention<T>(const ck_tile::HostTensor<T>&,       \
                                           const ck_tile::HostTensor<T>&,       \
                                           const ck_tile::HostTensor<T>&,       \
                                           const ck_tile::HostTensor<int32_t>&, \
                                           const ck_tile::HostTensor<int32_t>&, \
                                           ck_tile::HostTensor<T>&,             \
                                           int,                                 \
                                           int,                                 \
                                           int,                                 \
                                           int,                                 \
                                           int,                                 \
                                           int,                                 \
                                           int,                                 \
                                           bool,                                \
                                           bool,                                \
                                           bool,                                \
                                           int,                                 \
                                           int,                                 \
                                           const ck_tile::stream_config&,       \
                                           const std::string&,                  \
                                           const sparse_attn_bias_args&,        \
                                           float,                               \
                                           float,                               \
                                           const std::vector<int32_t>&,         \
                                           const std::vector<int32_t>&,         \
                                           const std::vector<int32_t>&,         \
                                           const std::vector<int32_t>&)

#define INSTANTIATE_SPARGE(T)                                                \
    template float sparge_sparse_attention<T>(const ck_tile::HostTensor<T>&, \
                                              const ck_tile::HostTensor<T>&, \
                                              const ck_tile::HostTensor<T>&, \
                                              ck_tile::HostTensor<T>&,       \
                                              int,                           \
                                              int,                           \
                                              int,                           \
                                              int,                           \
                                              int,                           \
                                              int,                           \
                                              int,                           \
                                              bool,                          \
                                              bool,                          \
                                              bool,                          \
                                              const sparge_hyperparam_args&, \
                                              const std::string&,            \
                                              bool,                          \
                                              int,                           \
                                              int,                           \
                                              int,                           \
                                              float*,                        \
                                              const ck_tile::stream_config&, \
                                              const sparse_attn_bias_args&,  \
                                              float,                         \
                                              float,                         \
                                              const std::vector<int32_t>&,   \
                                              const std::vector<int32_t>&,   \
                                              const std::vector<int32_t>&,   \
                                              const std::vector<int32_t>&,   \
                                              const std::vector<int32_t>&,   \
                                              std::vector<int32_t>*,         \
                                              std::vector<int32_t>*)

INSTANTIATE_JENGA(ck_tile::half_t);
INSTANTIATE_JENGA(ck_tile::bf16_t);
INSTANTIATE_VSA(ck_tile::half_t);
INSTANTIATE_VSA(ck_tile::bf16_t);
INSTANTIATE_SPARGE(ck_tile::half_t);
INSTANTIATE_SPARGE(ck_tile::bf16_t);
INSTANTIATE_SPARGE_SAGE(ck_tile::bf16_t, ck_tile::fp8_t);
INSTANTIATE_SPARGE_SAGE(ck_tile::half_t, ck_tile::fp8_t);
INSTANTIATE_SPARGE_SAGE(ck_tile::bf16_t, ck_tile::bf16_t);
INSTANTIATE_SPARGE_SAGE(ck_tile::half_t, ck_tile::half_t);

#undef INSTANTIATE_JENGA
#undef INSTANTIATE_VSA
#undef INSTANTIATE_SPARGE
#undef INSTANTIATE_SPARGE_SAGE
