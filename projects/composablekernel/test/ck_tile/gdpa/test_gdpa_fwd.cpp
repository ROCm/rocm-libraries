// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// gdpa_fwd against the CPU reference on gfx1250: both kernels (the K/V-resident one on a grid
// that fills the CUs twice over with at most 384 keys, the q-loop otherwise), batch and group
// mode, MHA and GQA, key lengths around a key tile and the resident limit.

#include "gdpa_fwd_runner.hpp"

#include <hip/hip_runtime.h>

#include <gtest/gtest.h>

#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

int num_cus()
{
    int device = 0;
    hipDeviceProp_t props{};
    if(hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&props, device) != hipSuccess)
        return 0;
    return props.multiProcessorCount;
}

// the kernel the dispatcher should take: GFX125_GDPA_RESIDENT in codegen/ops/gdpa_fwd.py
bool expect_resident(int batch, int nhead_q, int max_seqlen_q, int max_seqlen_k)
{
    return max_seqlen_k > 0 && max_seqlen_k <= 384 &&
           1LL * batch * nhead_q * ((max_seqlen_q + 12287) / 12288) >= 2LL * num_cus();
}

template <typename DataTypeConfig>
void run_case(gdpa_fwd_problem problem, int max_seqlen_q, int max_seqlen_k)
{
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    std::string kname;
    config.selected_kernel       = &kname;
    const gdpa_fwd_result result = run_gdpa_fwd<DataTypeConfig>(problem, config);
    ASSERT_EQ(result, gdpa_fwd_result::success);
    const bool resident =
        expect_resident(problem.batch, problem.nhead_q, max_seqlen_q, max_seqlen_k);
    EXPECT_NE(kname.find(resident ? "_resident_" : "_qloop_"), std::string::npos) << kname;
}

// (dtype, group mode, (nhead_q, nhead_k), keys, queries, grid big enough for the resident kernel)
using Param = std::tuple<std::string, bool, std::tuple<int, int>, int, int, bool>;

class GdpaFwd : public testing::TestWithParam<Param>
{
};

TEST_P(GdpaFwd, MatchesReference)
{
    const auto [dtype, group, heads, keys, queries, big_grid] = GetParam();
    const auto [nhead_q, nhead_k]                             = heads;

    gdpa_fwd_problem p;
    p.mode    = group ? mode_enum::group : mode_enum::batch;
    p.nhead_q = nhead_q;
    p.nhead_k = nhead_k;
    // a big grid: as many batches as fill the CUs twice over, one workgroup a batch and head
    p.batch = big_grid ? (2 * num_cus() + nhead_q - 1) / nhead_q : 3;
    p.scale = 1.f / 16;
    if(group)
    {
        // jagged: the batches' lengths below the longest by up to 4 (none below 0 / 1 key)
        p.seqlen_q.clear();
        p.seqlen_k.clear();
        for(int b = 0; b < p.batch; ++b)
        {
            p.seqlen_q.push_back(b == 0 ? queries : std::max(0, queries - b % 5));
            p.seqlen_k.push_back(b == 0 ? keys : std::max(1, keys - b % 5));
        }
    }
    else
    {
        p.seqlen_q = {queries};
        p.seqlen_k = {keys};
    }
    if(dtype == "fp16")
        run_case<GdpaFwdFp16>(p, queries, keys);
    else
        run_case<GdpaFwdBf16>(p, queries, keys);
}

std::string param_name(const testing::TestParamInfo<Param>& info)
{
    const auto [dtype, group, heads, keys, queries, big_grid] = info.param;
    std::ostringstream s;
    s << dtype << (group ? "_group" : "_batch") << "_h" << std::get<0>(heads) << "_"
      << std::get<1>(heads) << "_k" << keys << "_q" << queries << (big_grid ? "_big" : "_small");
    return s.str();
}

const std::vector<std::tuple<int, int>> kHeads{{3, 3}, {4, 1}};

// the q-loop on a small grid, up to 5252 queries (several query tiles a workgroup)
INSTANTIATE_TEST_SUITE_P(SmallGrid,
                         GdpaFwd,
                         testing::Combine(testing::Values("fp16", "bf16"),
                                          testing::Bool(),
                                          testing::ValuesIn(kHeads),
                                          testing::Values(1, 33, 256, 384, 385, 1000),
                                          testing::Values(1, 100, 5252),
                                          testing::Values(false)),
                         param_name);

// a grid that fills the CUs twice over: resident up to 384 keys, the q-loop past them
INSTANTIATE_TEST_SUITE_P(BigGrid,
                         GdpaFwd,
                         testing::Combine(testing::Values("fp16", "bf16"),
                                          testing::Bool(),
                                          testing::ValuesIn(kHeads),
                                          testing::Values(1, 33, 256, 384, 385, 1000),
                                          testing::Values(1, 100),
                                          testing::Values(true)),
                         param_name);

// group mode with a batch without keys and one without queries (O of the first all zeros)
TEST(GdpaFwdEdge, EmptyBatches)
{
    for(bool big_grid : {false, true})
    {
        gdpa_fwd_problem p;
        p.mode    = mode_enum::group;
        p.nhead_q = 3;
        p.nhead_k = 3;
        p.batch   = big_grid ? (2 * num_cus() + 2) / 3 : 4;
        p.scale   = 1.f / 16;
        p.seqlen_q.assign(p.batch, 200);
        p.seqlen_k.assign(p.batch, 256);
        p.seqlen_k[1] = 0;
        p.seqlen_q[2] = 0;
        run_case<GdpaFwdBf16>(p, 200, 256);
    }
}

TEST(GdpaFwdEdge, UnsupportedHeadDim)
{
    gdpa_fwd_problem p;
    p.hdim = 64;
    gdpa_fwd_run_config c;
    c.repeat = 0;
    EXPECT_EQ(run_gdpa_fwd<GdpaFwdBf16>(p, c), gdpa_fwd_result::no_instance);
}

} // namespace
