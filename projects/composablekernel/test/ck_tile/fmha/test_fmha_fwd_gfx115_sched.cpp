// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <string>
#include <tuple>
#include <vector>

#include "example/ck_tile/01_fmha/fmha_fwd.hpp"
#include "example/ck_tile/01_fmha/fmha_fwd_runner.hpp"

#include "gtest/gtest.h"

using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;

namespace {

const ck_tile::stream_config kStreamConfig{
    nullptr, // stream_id_
    false,   // time_kernel_
    1,       // log_level_
    0,       // cold_niters_
    1,       // nrepeat_
    true,    // is_gpu_timer_
    false,   // flush_cache_
    1,       // rotating_count_
};

template <typename DataTypeConfig>
fwd_result run_case(mode_enum mode,
                    int batch,
                    int nhead,
                    int nhead_k,
                    const std::vector<int>& seqlen_qs,
                    const std::vector<int>& seqlen_ks,
                    int hdim,
                    bool lse,
                    const std::string& mask_str)
{
    return fmha_fwd_run<DataTypeConfig>(mode,
                                        batch,
                                        nhead,
                                        nhead_k,
                                        seqlen_qs,
                                        seqlen_ks,
                                        hdim,
                                        hdim,
                                        0,        // seqlen_knew
                                        {-1},     // seqlen_qpads
                                        {-1},     // seqlen_kpads
                                        {},       // q_eff_lens_per_batch
                                        {},       // kv_eff_lens_per_batch
                                        0,        // rotary_dim
                                        true,     // i_perm
                                        true,     // o_perm
                                        0.0f,     // scale_s
                                        0.0f,     // logits_soft_cap
                                        true,     // is_v_rowmajor
                                        lse,      // lse
                                        0,        // page_block_size
                                        false,    // use_cache_batch_idx
                                        "n",      // bias_str
                                        0.0f,     // p_drop
                                        0,        // drop_seed
                                        0,        // drop_offset
                                        false,    // drop_prefs
                                        mask_str, // mask_str
                                        "n",      // qscale_str
                                        true,     // is_rotary_interleaved
                                        1,        // num_splits
                                        "uf",     // init_method
                                        11939,    // seed
                                        1,        // do_validation
                                        0,        // init_sink_value
                                        0,        // pack_gqa
                                        kStreamConfig);
}

using CaseParam = std::tuple<std::string, // dtype
                             int,         // hdim
                             mode_enum,   // mode
                             bool,        // lse
                             std::string  // mask_str
                             >;

class FmhaFwdGfx115Sched : public TestWithParam<CaseParam>
{
};

TEST_P(FmhaFwdGfx115Sched, CpuValidated)
{
    if(ck_tile::get_device_name().compare(0, 6, "gfx115") != 0)
        GTEST_SKIP() << "gfx115-only qr_gfx115_sched regression";

    const auto [dtype, hdim, mode, lse, mask_str] = GetParam();
    const int batch                               = (mode == mode_enum::group) ? 2 : 2;
    const std::vector<int> seqlen_qs =
        (mode == mode_enum::group) ? std::vector<int>{137, 259} : std::vector<int>{259};
    const std::vector<int> seqlen_ks =
        (mode == mode_enum::group) ? std::vector<int>{193, 129} : std::vector<int>{193};

    const auto result =
        (dtype == "bf16")
            ? run_case<FmhaFwdBf16>(mode, batch, 8, 2, seqlen_qs, seqlen_ks, hdim, lse, mask_str)
            : run_case<FmhaFwdFp16>(mode, batch, 8, 2, seqlen_qs, seqlen_ks, hdim, lse, mask_str);

    ASSERT_EQ(result, fwd_result::success);
}

INSTANTIATE_TEST_SUITE_P(D256AndD512Matrix,
                         FmhaFwdGfx115Sched,
                         Combine(Values("bf16", "fp16"),
                                 Values(256, 512),
                                 Values(mode_enum::batch, mode_enum::group),
                                 Values(false, true),
                                 Values("0", "t", "b", "b:128,0")));

} // namespace
