// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShallowRaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp>
#include <hipdnn_test_sdk/utilities/RaggedSdpaTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>
#include <hipdnn_test_sdk/utilities/detail/GradientCheckUtilities.hpp>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using hipdnn_test_sdk::detail::safeTestTypeCast;

// ---------------------------------------------------------------------------
// TypePair helper for TYPED_TEST
// ---------------------------------------------------------------------------

template <typename T1, typename T2>
struct TypePair
{
    using First = T1;
    using Second = T2;
};

// ---------------------------------------------------------------------------
// Fp64 precision unit tests
// ---------------------------------------------------------------------------

TEST(TestCpuFpReferenceSdpaFp64, SanityCheck)
{
    // [B=1, H=1, Sq=2, Skv=2, D=2, Dv=2]
    // Q[0,0,0,:] = [1,0], Q[0,0,1,:] = [0,1]
    // K[0,0,0,:] = [1,0], K[0,0,1,:] = [0,1]
    // V[0,0,0,:] = [1,2], V[0,0,1,:] = [3,4]
    // No attention scale given: 1.0, no scaling.

    Tensor<double> q({1, 1, 2, 2});
    Tensor<double> k({1, 1, 2, 2});
    Tensor<double> v({1, 1, 2, 2});
    Tensor<double> o({1, 1, 2, 2});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    q.setHostValue(1.0, 0, 0, 0, 0);
    q.setHostValue(1.0, 0, 0, 1, 1);

    k.setHostValue(1.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 1, 1);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 0, 1);
    v.setHostValue(3.0, 0, 0, 1, 0);
    v.setHostValue(4.0, 0, 0, 1, 1);

    CpuFpReferenceSdpa::forward(q, k, v, o);

    // Expected with the default scale of 1.0:
    // sq=0: S[0]=scale, S[1]=0 → P[0]=1/(1+exp(-scale)), P[1]=exp(-scale)/(1+exp(-scale))
    // sq=1: S[0]=0, S[1]=scale → P[0]=exp(-scale)/(1+exp(-scale)), P[1]=1/(1+exp(-scale))
    const float scale = 1.0f; // no attention scale given
    const float eLow = std::exp(-scale);
    const float sumExp = 1.0f + eLow;
    const float pHigh = 1.0f / sumExp; // weight for the matching kv token
    const float pLow = eLow / sumExp; // weight for the non-matching kv token

    const double tol = 1e-5;

    // sq=0 biased toward kv=0 (V=[1,2])
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), static_cast<double>(pHigh * 1.0f + pLow * 3.0f), tol);
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 1), static_cast<double>(pHigh * 2.0f + pLow * 4.0f), tol);

    // sq=1 biased toward kv=1 (V=[3,4])
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), static_cast<double>(pLow * 1.0f + pHigh * 3.0f), tol);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 1), static_cast<double>(pLow * 2.0f + pHigh * 4.0f), tol);
}

TEST(TestCpuFpReferenceSdpaFp64, DefaultScaleIsOne)
{
    // An absent attention scale is 1.0 (no scaling), cuDNN's default, at any head size.
    // Q[0,0,0,0]=1, rest zero; K[0,0,0,0]=1 (dot=1), K[0,0,1,:]=0 (dot=0).
    const int64_t headDim = 4;

    Tensor<double> q({1, 1, 1, headDim});
    Tensor<double> k({1, 1, 2, headDim});
    Tensor<double> v({1, 1, 2, 1});
    Tensor<double> o({1, 1, 1, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);
    v.fillWithValue(0.0);

    q.setHostValue(1.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 0, 0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);

    CpuFpReferenceSdpa::forward(q, k, v, o);

    // S[0] = 1 * scale, S[1] = 0
    // P[0] = 1/(1+exp(-scale)), P[1] = exp(-scale)/(1+exp(-scale))
    const float defaultScale = 1.0f;
    const float e1 = std::exp(-defaultScale);
    const float sumE = 1.0f + e1;
    const float p0 = 1.0f / sumE;
    const float p1 = e1 / sumE;
    const auto expected = static_cast<double>(p0 * 1.0f + p1 * 2.0f);

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), expected, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, CustomScale)
{
    // Verify that an explicit attnScaleValue overrides the default of 1.0.
    const int64_t headDim = 4;

    Tensor<double> q({1, 1, 1, headDim});
    Tensor<double> k({1, 1, 2, headDim});
    Tensor<double> v({1, 1, 2, 1});
    Tensor<double> oDefault({1, 1, 1, 1});
    Tensor<double> oCustom({1, 1, 1, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);
    v.fillWithValue(0.0);

    q.setHostValue(1.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);

    CpuFpReferenceSdpa::forward(q, k, v, oDefault); // default scale = 1.0
    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        oCustom,
        SdpaFwdOptions<float>{}.setScale(std::optional<float>{2.0f})); // custom scale = 2.0

    // Expected with custom scale = 2.0: S[0]=2, S[1]=0
    const float customScale = 2.0f;
    const float e1Custom = std::exp(-customScale);
    const float sumCustom = 1.0f + e1Custom;
    const float p0Custom = 1.0f / sumCustom;
    const float p1Custom = e1Custom / sumCustom;
    const auto expectedCustom = static_cast<double>(p0Custom * 1.0f + p1Custom * 2.0f);

    EXPECT_NEAR(oCustom.getHostValue(0, 0, 0, 0), expectedCustom, 1e-5);

    // Custom scale result must differ from default scale result
    EXPECT_NE(oDefault.getHostValue(0, 0, 0, 0), oCustom.getHostValue(0, 0, 0, 0));
}

TEST(TestCpuFpReferenceSdpaFp64, WithAttnMask)
{
    // Same Q/K/V as SanityCheck, but with an additive mask that suppresses kv=1 for sq=0.
    Tensor<double> q({1, 1, 2, 2});
    Tensor<double> k({1, 1, 2, 2});
    Tensor<double> v({1, 1, 2, 2});
    Tensor<double> o({1, 1, 2, 2});
    Tensor<float> mask({2, 2}); // [Sq, Skv]

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    q.setHostValue(1.0, 0, 0, 0, 0);
    q.setHostValue(1.0, 0, 0, 1, 1);

    k.setHostValue(1.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 1, 1);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 0, 1);
    v.setHostValue(3.0, 0, 0, 1, 0);
    v.setHostValue(4.0, 0, 0, 1, 1);

    // For sq=0: block kv=1 with a large negative value
    mask.setHostValue(0.0f, 0, 0);
    mask.setHostValue(-1e4f, 0, 1);
    // For sq=1: no masking
    mask.setHostValue(0.0f, 1, 0);
    mask.setHostValue(0.0f, 1, 1);

    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(&mask));

    // sq=0: kv=1 is masked → O ≈ V[0,0,0,:] = [1, 2]
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 1.0, 1e-3);
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 1), 2.0, 1e-3);

    // sq=1: unmasked, biased toward kv=1 (higher score) → O closer to V[0,0,1,:]=[3,4]
    EXPECT_GT(o.getHostValue(0, 0, 1, 0), 2.0);
    EXPECT_GT(o.getHostValue(0, 0, 1, 1), 3.0);
}

namespace
{

template <class MaskT>
void expectTypedMaskMatchesFloatMask()
{
    // Skv=4 with distinct, exactly representable mask values: softmax is shift-invariant, so a
    // uniform mask would pass even if the mask were misread.
    Tensor<float> q({1, 1, 2, 4});
    Tensor<float> k({1, 1, 4, 4});
    Tensor<float> v({1, 1, 4, 4});
    Tensor<float> oFloatMask({1, 1, 2, 4});
    Tensor<float> oTypedMask({1, 1, 2, 4});
    Tensor<float> floatMask({2, 4});
    Tensor<MaskT> typedMask({2, 4});

    q.fillWithRandomValues(-1.0f, 1.0f, 301);
    k.fillWithRandomValues(-1.0f, 1.0f, 302);
    v.fillWithRandomValues(-1.0f, 1.0f, 303);

    const std::array<std::array<float, 4>, 2> values
        = {{{0.0f, -0.5f, 1.0f, -2.0f}, {0.25f, 1.5f, -1.0f, 0.5f}}};
    for(size_t sq = 0; sq < 2; ++sq)
    {
        for(size_t skv = 0; skv < 4; ++skv)
        {
            const auto sqIdx = static_cast<int64_t>(sq);
            const auto skvIdx = static_cast<int64_t>(skv);
            floatMask.setHostValue(values.at(sq).at(skv), sqIdx, skvIdx);
            typedMask.setHostValue(static_cast<MaskT>(values.at(sq).at(skv)), sqIdx, skvIdx);
        }
    }

    CpuFpReferenceSdpa::forward<float, float, float, float, float, float>(
        q, k, v, oFloatMask, SdpaFwdOptions<float>{}.setMask(&floatMask));
    CpuFpReferenceSdpa::forward<float, float, float, float, float, MaskT>(
        q, k, v, oTypedMask, SdpaFwdOptions<MaskT>{}.setMask(&typedMask));

    for(int sq = 0; sq < 2; ++sq)
    {
        for(int d = 0; d < 4; ++d)
        {
            EXPECT_EQ(oTypedMask.getHostValue(0, 0, sq, d), oFloatMask.getHostValue(0, 0, sq, d));
        }
    }
}

} // namespace

TEST(TestCpuFpReferenceSdpa, HalfMaskMatchesFloatMask)
{
    expectTypedMaskMatchesFloatMask<half>();
}

TEST(TestCpuFpReferenceSdpa, Bfloat16MaskMatchesFloatMask)
{
    expectTypedMaskMatchesFloatMask<bfloat16>();
}

TEST(TestCpuFpReferenceSdpaFp64, GqaSupport)
{
    // H=4, Hkv=2: each KV head serves 2 Q heads.
    // Skv=1: softmax is trivially 1.0, so O = V[b, kvHead, 0, :].
    Tensor<double> q({1, 4, 1, 2});
    Tensor<double> k({1, 2, 1, 2});
    Tensor<double> v({1, 2, 1, 2});
    Tensor<double> o({1, 4, 1, 2});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 0, 1); // V[kvHead=0] = [1, 2]
    v.setHostValue(3.0, 0, 1, 0, 0);
    v.setHostValue(4.0, 0, 1, 0, 1); // V[kvHead=1] = [3, 4]

    CpuFpReferenceSdpa::forward(q, k, v, o);

    const double tol = 1e-5;

    // h=0,1: kvHead = h/2 = 0 → O = V[0,0,0,:] = [1, 2]
    for(int64_t h = 0; h < 2; ++h)
    {
        EXPECT_NEAR(o.getHostValue(0, h, 0, 0), 1.0, tol);
        EXPECT_NEAR(o.getHostValue(0, h, 0, 1), 2.0, tol);
    }

    // h=2,3: kvHead = h/2 = 1 → O = V[0,1,0,:] = [3, 4]
    for(int64_t h = 2; h < 4; ++h)
    {
        EXPECT_NEAR(o.getHostValue(0, h, 0, 0), 3.0, tol);
        EXPECT_NEAR(o.getHostValue(0, h, 0, 1), 4.0, tol);
    }
}

TEST(TestCpuFpReferenceSdpaFp64, MqaSupport)
{
    // H=4, Hkv=1: single KV head for all Q heads.
    // Skv=1: O = V[0, 0, 0, :] for all Q heads.
    Tensor<double> q({1, 4, 1, 2});
    Tensor<double> k({1, 1, 1, 2});
    Tensor<double> v({1, 1, 1, 2});
    Tensor<double> o({1, 4, 1, 2});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(5.0, 0, 0, 0, 0);
    v.setHostValue(6.0, 0, 0, 0, 1); // V[kvHead=0] = [5, 6]

    CpuFpReferenceSdpa::forward(q, k, v, o);

    const double tol = 1e-5;

    for(int64_t h = 0; h < 4; ++h)
    {
        EXPECT_NEAR(o.getHostValue(0, h, 0, 0), 5.0, tol);
        EXPECT_NEAR(o.getHostValue(0, h, 0, 1), 6.0, tol);
    }
}

TEST(TestCpuFpReferenceSdpaFp64, GqaDifferentKVHeads)
{
    // H=4, Hk=2, Hv=1, Skv=2: K has 2 heads, V has 1 head.
    // With Skv=2, distinct K-head values produce different attention patterns,
    // verifying both K-head and V-head mappings.
    // K head 0: [1,0] at skv=0, [0,0] at skv=1 → Q·K biased toward skv=0
    // K head 1: [0,0] at skv=0, [1,0] at skv=1 → Q·K biased toward skv=1
    // V head 0: [1,2] at skv=0, [3,4] at skv=1
    // Q heads 0,1 → K head 0 (biased toward V[skv=0]=[1,2])
    // Q heads 2,3 → K head 1 (biased toward V[skv=1]=[3,4])
    Tensor<double> q({1, 4, 1, 2});
    Tensor<double> k({1, 2, 2, 2});
    Tensor<double> v({1, 1, 2, 2});
    Tensor<double> o({1, 4, 1, 2});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    // Q: all heads have query [1, 0]
    for(int64_t h = 0; h < 4; ++h)
    {
        q.setHostValue(1.0, 0, h, 0, 0);
    }

    // K head 0: [1,0] at skv=0, [0,0] at skv=1
    k.setHostValue(1.0, 0, 0, 0, 0);
    // K head 1: [0,0] at skv=0, [1,0] at skv=1
    k.setHostValue(1.0, 0, 1, 1, 0);

    // V head 0: [1,2] at skv=0, [3,4] at skv=1
    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 0, 1);
    v.setHostValue(3.0, 0, 0, 1, 0);
    v.setHostValue(4.0, 0, 0, 1, 1);

    CpuFpReferenceSdpa::forward(q, k, v, o);

    const float scale = 1.0f; // no attention scale given
    const float eLow = std::exp(-scale);
    const float sumExp = 1.0f + eLow;
    const float pHigh = 1.0f / sumExp;
    const float pLow = eLow / sumExp;
    const double tol = 1e-5;

    // Q heads 0,1 → K head 0 → biased toward skv=0: O ≈ pHigh*V[0] + pLow*V[1]
    const auto expectedK0D0 = static_cast<double>(pHigh * 1.0f + pLow * 3.0f);
    const auto expectedK0D1 = static_cast<double>(pHigh * 2.0f + pLow * 4.0f);
    for(int64_t h = 0; h < 2; ++h)
    {
        EXPECT_NEAR(o.getHostValue(0, h, 0, 0), expectedK0D0, tol);
        EXPECT_NEAR(o.getHostValue(0, h, 0, 1), expectedK0D1, tol);
    }

    // Q heads 2,3 → K head 1 → biased toward skv=1: O ≈ pLow*V[0] + pHigh*V[1]
    const auto expectedK1D0 = static_cast<double>(pLow * 1.0f + pHigh * 3.0f);
    const auto expectedK1D1 = static_cast<double>(pLow * 2.0f + pHigh * 4.0f);
    for(int64_t h = 2; h < 4; ++h)
    {
        EXPECT_NEAR(o.getHostValue(0, h, 0, 0), expectedK1D0, tol);
        EXPECT_NEAR(o.getHostValue(0, h, 0, 1), expectedK1D1, tol);
    }
}

TEST(TestCpuFpReferenceSdpaFp64, AttnMaskBroadcastRank2)
{
    // Rank-2 mask [1, Skv]: dim[0]=1 broadcasts over all sq (and also over batch and head
    // which are absent from the rank-2 mask).
    Tensor<double> q({1, 1, 2, 2});
    Tensor<double> k({1, 1, 2, 2});
    Tensor<double> v({1, 1, 2, 2});
    Tensor<double> o({1, 1, 2, 2});
    Tensor<float> mask({1, 2}); // [1, Skv]

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    q.setHostValue(1.0, 0, 0, 0, 0);
    q.setHostValue(1.0, 0, 0, 1, 1);

    k.setHostValue(1.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 1, 1);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 0, 1);
    v.setHostValue(3.0, 0, 0, 1, 0);
    v.setHostValue(4.0, 0, 0, 1, 1);

    // Block kv=1 for ALL sq positions (mask broadcasts over sq via dim[0]=1)
    mask.setHostValue(0.0f, 0, 0);
    mask.setHostValue(-1e4f, 0, 1);

    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(&mask));

    // Both sq=0 and sq=1 should have O ≈ V[0,0,0,:] = [1, 2]
    const double tol = 1e-3;
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 1.0, tol);
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 1), 2.0, tol);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), 1.0, tol);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 1), 2.0, tol);
}

TEST(TestCpuFpReferenceSdpaFp64, CausalMask)
{
    // causalMask=true: sq can attend to kv <= sq only.
    // [B=1, H=1, Sq=3, Skv=3, D=3, Dv=1]
    // Q[sq,:] = one-hot(sq), K[skv,:] = one-hot(skv) → dot(Q[sq], K[skv]) = δ(sq,skv)
    // V[skv,0] = skv+1: [1, 2, 3]
    // scale = 1.0 (none given), eNeg = exp(-scale)
    //
    // sq=0: only kv=0 unmasked, S[0]=scale → P[0]≈1       → O≈1
    // sq=1: kv=0,1 unmasked, S[0]=0, S[1]=scale           → O = eNeg/(1+eNeg)*1 + 1/(1+eNeg)*2
    // sq=2: all unmasked, S[0]=S[1]=0, S[2]=scale         → O = (eNeg+2*eNeg+3)/(2*eNeg+1)

    Tensor<double> q({1, 1, 3, 3});
    Tensor<double> k({1, 1, 3, 3});
    Tensor<double> v({1, 1, 3, 1});
    Tensor<double> o({1, 1, 3, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    // Q[sq,:] = one-hot(sq)
    q.setHostValue(1.0, 0, 0, 0, 0);
    q.setHostValue(1.0, 0, 0, 1, 1);
    q.setHostValue(1.0, 0, 0, 2, 2);

    // K[skv,:] = one-hot(skv)
    k.setHostValue(1.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 1, 1);
    k.setHostValue(1.0, 0, 0, 2, 2);

    // V[skv,0] = skv+1
    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);
    v.setHostValue(3.0, 0, 0, 2, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));

    const float scale = 1.0f; // no attention scale given
    const float eNeg = std::exp(-scale);

    // sq=0: only kv=0 unmasked → P[0]≈1 → O≈V[0,0]=1
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 1.0, 1e-3);

    // sq=1: kv=0,1 unmasked
    //   S[0]=0, S[1]=scale → maxVal=scale
    //   P[0]=eNeg/(1+eNeg), P[1]=1/(1+eNeg)
    const float p0sq1 = eNeg / (1.0f + eNeg);
    const float p1sq1 = 1.0f / (1.0f + eNeg);
    const auto expSq1 = static_cast<double>(p0sq1 * 1.0f + p1sq1 * 2.0f);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), expSq1, 1e-5);

    // sq=2: all kv unmasked
    //   S[0]=S[1]=0, S[2]=scale → maxVal=scale
    //   P[0]=P[1]=eNeg/(2*eNeg+1), P[2]=1/(2*eNeg+1)
    const float denom = 2.0f * eNeg + 1.0f;
    const auto expSq2 = static_cast<double>((eNeg * 1.0f + eNeg * 2.0f + 1.0f * 3.0f) / denom);
    EXPECT_NEAR(o.getHostValue(0, 0, 2, 0), expSq2, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, BottomRightCausalMaskLargerSkv)
{
    // Causal mask (leftBound=-1, rightBound=0) with BottomRight alignment.
    // Sq=2, Skv=4 → diagonal offset = Skv - Sq = 2.
    // Unmasked iff skv <= sq + offset + rightBound = sq + 2.
    // Q=K=0 → all unmasked scores equal → softmax is uniform over the unmasked set.
    // V = {1, 2, 3, 4} → output is the mean of unmasked V values.
    //
    // Expected mask (1=unmasked):
    //    ___kv____
    // q | 1 1 1 0   sq=0: skv ∈ [-∞, 2] → {0, 1, 2}    → mean(1,2,3)   = 6/3  = 2.0
    //   | 1 1 1 1   sq=1: skv ∈ [-∞, 3] → {0, 1, 2, 3} → mean(1,2,3,4) = 10/4 = 2.5

    Tensor<double> q({1, 1, 2, 1});
    Tensor<double> k({1, 1, 4, 1});
    Tensor<double> v({1, 1, 4, 1});
    Tensor<double> o({1, 1, 2, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);
    v.setHostValue(3.0, 0, 0, 2, 0);
    v.setHostValue(4.0, 0, 0, 3, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, false));

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 6.0 / 3.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), 10.0 / 4.0, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, BottomRightCausalMaskLargerSq)
{
    // Causal mask (leftBound=-1, rightBound=0) with BottomRight alignment.
    // Sq=4, Skv=2 → diagonal offset = Skv - Sq = -2.
    // Unmasked iff skv <= sq + offset + rightBound = sq - 2.
    // Q=K=0 → all unmasked scores equal → softmax is uniform over the unmasked set.
    // V = {1, 2} → output is the mean of unmasked V values.
    //
    // Expected mask (1=unmasked):
    //    _kv__
    //   | 0 0    sq=0: skv ∈ [-∞, -2] → {}     → fully masked, output = 0
    // q | 0 0    sq=1: skv ∈ [-∞, -1] → {}     → fully masked, output = 0
    //   | 1 0    sq=2: skv ∈ [-∞,  0] → {0}    → mean(1)   = 1.0
    //   | 1 1    sq=3: skv ∈ [-∞,  1] → {0, 1} → mean(1,2) = 1.5

    Tensor<double> q({1, 1, 4, 1});
    Tensor<double> k({1, 1, 2, 1});
    Tensor<double> v({1, 1, 2, 1});
    Tensor<double> o({1, 1, 4, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, false));

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 0.0, 1e-5); // fully masked
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), 0.0, 1e-5); // fully masked
    EXPECT_NEAR(o.getHostValue(0, 0, 2, 0), 1.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 3, 0), 1.5, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, SlidingWindowTopLeftSquare)
{
    // Generic sliding window with leftBound=2, rightBound=1 (TopLeft alignment).
    // leftBound=2 keeps 2 keys ending at the diagonal (cuDNN), so with rightBound=1
    // the window is centered at sq, width 3. Square shape Sq=Skv=4.
    // Q=K=0 → all unmasked scores equal → softmax is uniform over the window.
    // V = {1, 2, 3, 4} → output is the mean of unmasked V values.
    //
    // Expected mask (1=unmasked):
    //    ___kv_____
    // q | 1 1 0 0   sq=0: skv ∈ [-1, 1] → {0, 1}      → mean(1,2)     = 1.5
    //   | 1 1 1 0   sq=1: skv ∈ [ 0, 2] → {0, 1, 2}   → mean(1,2,3)   = 2.0
    //   | 0 1 1 1   sq=2: skv ∈ [ 1, 3] → {1, 2, 3}   → mean(2,3,4)   = 3.0
    //   | 0 0 1 1   sq=3: skv ∈ [ 2, 4] → {2, 3}      → mean(3,4)     = 3.5

    Tensor<double> q({1, 1, 4, 1});
    Tensor<double> k({1, 1, 4, 1});
    Tensor<double> v({1, 1, 4, 1});
    Tensor<double> o({1, 1, 4, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);
    v.setHostValue(3.0, 0, 0, 2, 0);
    v.setHostValue(4.0, 0, 0, 3, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(2, 1, true));

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), (1.0 + 2.0) / 2.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), (1.0 + 2.0 + 3.0) / 3.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 2, 0), (2.0 + 3.0 + 4.0) / 3.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 3, 0), (3.0 + 4.0) / 2.0, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, SlidingWindowAsymmetricTopLeft)
{
    // Generic sliding window with leftBound=3, rightBound=1 (TopLeft alignment).
    // Asymmetric window (wider on the left) with Sq=4, Skv=5.
    // Unmasked iff (sq - leftBound) < skv <= (sq + rightBound)
    //
    // Expected mask (1=unmasked):
    //    _____kv______
    // q | 1 1 0 0 0    sq=0: skv ∈ [-2, 1] → {0, 1}         → mean(1,2)       = 1.5
    //   | 1 1 1 0 0    sq=1: skv ∈ [-1, 2] → {0, 1, 2}      → mean(1,2,3)     = 2.0
    //   | 1 1 1 1 0    sq=2: skv ∈ [ 0, 3] → {0, 1, 2, 3}   → mean(1,2,3,4)   = 2.5
    //   | 0 1 1 1 1    sq=3: skv ∈ [ 1, 4] → {1, 2, 3, 4}   → mean(2,3,4,5)   = 3.5

    Tensor<double> q({1, 1, 4, 1});
    Tensor<double> k({1, 1, 5, 1});
    Tensor<double> v({1, 1, 5, 1});
    Tensor<double> o({1, 1, 4, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);
    v.setHostValue(3.0, 0, 0, 2, 0);
    v.setHostValue(4.0, 0, 0, 3, 0);
    v.setHostValue(5.0, 0, 0, 4, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(3, 1, true));

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), (1.0 + 2.0) / 2.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), (1.0 + 2.0 + 3.0) / 3.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 2, 0), (1.0 + 2.0 + 3.0 + 4.0) / 4.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 3, 0), (2.0 + 3.0 + 4.0 + 5.0) / 4.0, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, SlidingWindowAsymmetricBottomRight)
{
    // Generic sliding window with leftBound=3, rightBound=1 (BottomRight alignment).
    // Asymmetric window (wider on the left) with Sq=4, Skv=5.
    // diagonal offset = Skv - Sq = 1.
    // Unmasked iff (sq + offset - leftBound) < skv <= (sq + offset + rightBound)
    //         iff (sq - 1)                  <= skv <= (sq + 2)
    //
    // Expected mask (1=unmasked):
    //    _____kv______
    // q | 1 1 1 0 0    sq=0: skv ∈ [-1, 2] → {0, 1, 2}      → mean(1,2,3)     = 2.0
    //   | 1 1 1 1 0    sq=1: skv ∈ [ 0, 3] → {0, 1, 2, 3}   → mean(1,2,3,4)   = 2.5
    //   | 0 1 1 1 1    sq=2: skv ∈ [ 1, 4] → {1, 2, 3, 4}   → mean(2,3,4,5)   = 3.5
    //   | 0 0 1 1 1    sq=3: skv ∈ [ 2, 5] → {2, 3, 4}      → mean(3,4,5)     = 4.0

    Tensor<double> q({1, 1, 4, 1});
    Tensor<double> k({1, 1, 5, 1});
    Tensor<double> v({1, 1, 5, 1});
    Tensor<double> o({1, 1, 4, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);
    v.setHostValue(3.0, 0, 0, 2, 0);
    v.setHostValue(4.0, 0, 0, 3, 0);
    v.setHostValue(5.0, 0, 0, 4, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(3, 1, false));

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), (1.0 + 2.0 + 3.0) / 3.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), (1.0 + 2.0 + 3.0 + 4.0) / 4.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 2, 0), (2.0 + 3.0 + 4.0 + 5.0) / 4.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 3, 0), (3.0 + 4.0 + 5.0) / 3.0, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, SlidingWindowBottomRightLargerSkv)
{
    // Generic sliding window with leftBound=2, rightBound=1, BottomRight alignment.
    // Sq=2, Skv=4 → diagonal offset = Skv - Sq = 2.
    // Unmasked iff (sq + offset - leftBound) < skv <= (sq + offset + rightBound)
    //         iff (sq + 1)                  <= skv <= (sq + 3)
    //
    // Expected mask (1=unmasked):
    //    ___kv____
    // q | 0 1 1 1   sq=0: skv ∈ [1, 3] → {1, 2, 3} → mean(2,3,4) = 3.0
    //   | 0 0 1 1   sq=1: skv ∈ [2, 4] → {2, 3}    → mean(3,4)   = 3.5

    Tensor<double> q({1, 1, 2, 1});
    Tensor<double> k({1, 1, 4, 1});
    Tensor<double> v({1, 1, 4, 1});
    Tensor<double> o({1, 1, 2, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);
    v.setHostValue(3.0, 0, 0, 2, 0);
    v.setHostValue(4.0, 0, 0, 3, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(2, 1, false));

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), (2.0 + 3.0 + 4.0) / 3.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), (3.0 + 4.0) / 2.0, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, SlidingWindowBottomRightLargerSq)
{
    // Generic sliding window with leftBound=2, rightBound=1, BottomRight alignment.
    // Sq=4, Skv=2 → diagonal offset = Skv - Sq = -2.
    // Unmasked iff (sq - 2 - 2) < skv <= (sq - 2 + 1)
    //         iff (sq - 3)      <= skv <= (sq - 1)
    //
    // Expected mask (1=unmasked):
    //    _kv__
    //   | 0 0    sq=0: skv ∈ [-3, -1] → {}        → fully masked, output = 0
    // q | 1 0    sq=1: skv ∈ [-2,  0] → {0}       → mean(1)   = 1.0
    //   | 1 1    sq=2: skv ∈ [-1,  1] → {0, 1}    → mean(1,2) = 1.5
    //   | 1 1    sq=3: skv ∈ [ 0,  2] → {0, 1}    → mean(1,2) = 1.5

    Tensor<double> q({1, 1, 4, 1});
    Tensor<double> k({1, 1, 2, 1});
    Tensor<double> v({1, 1, 2, 1});
    Tensor<double> o({1, 1, 4, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 1, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(2, 1, false));

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 0.0, 1e-5); // fully masked
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), 1.0, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 2, 0), 1.5, 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 3, 0), 1.5, 1e-5);
}

TEST(TestCpuFpReferenceSdpaFp64, LeftBoundKeepsLKeysIncludingDiagonalLikeCudnn)
{
    // cuDNN's left bound: leftBound = L keeps the L keys ending at the diagonal,
    // i.e. skv > sq - L (cudnn-frontend sliding_window_mask keeps col + L > row).
    // With L = 2, TopLeft, query 5 attends to keys {4, 5}, not {3, 4, 5}.
    // Q=K=0 makes the softmax uniform over the kept keys; V = {1..6}.
    constexpr int64_t SEQ = 6;
    Tensor<double> q({1, 1, SEQ, 1});
    Tensor<double> k({1, 1, SEQ, 1});
    Tensor<double> v({1, 1, SEQ, 1});
    Tensor<double> o({1, 1, SEQ, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);
    for(int64_t s = 0; s < SEQ; ++s)
    {
        v.setHostValue(static_cast<double>(s + 1), 0, 0, s, 0);
    }

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(2, 0, true));

    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 1.0, 1e-5); // keys {0}
    for(int64_t s = 1; s < SEQ; ++s)
    {
        // keys {s - 1, s} -> mean(s, s + 1)
        EXPECT_NEAR(o.getHostValue(0, 0, s, 0), static_cast<double>(s) + 0.5, 1e-5)
            << "query " << s;
    }

    // L = 1 keeps only the diagonal.
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(1, 0, true));
    for(int64_t s = 0; s < SEQ; ++s)
    {
        EXPECT_NEAR(o.getHostValue(0, 0, s, 0), static_cast<double>(s + 1), 1e-5) << "query " << s;
    }
}

TEST(TestCpuFpReferenceSdpaFp64, CausalMaskFutureTokensHaveNoEffect)
{
    // Verify the causal property: changing V values at masked (future) kv positions
    // produces identical output, since those positions contribute zero probability.
    // [B=1, H=1, Sq=2, Skv=3, D=2, Dv=2]
    // causalMask=true: sq=0 sees kv=0 only; sq=1 sees kv=0,1; kv=2 is always masked.

    Tensor<double> q({1, 1, 2, 2});
    Tensor<double> k({1, 1, 3, 2});
    Tensor<double> vBase({1, 1, 3, 2});
    Tensor<double> vAlt({1, 1, 3, 2}); // identical except kv=2 is wildly different
    Tensor<double> oBase({1, 1, 2, 2});
    Tensor<double> oAlt({1, 1, 2, 2});

    // Uniform Q and K so all unmasked scores are equal (softmax is uniform)
    q.fillWithValue(1.0);
    k.fillWithValue(1.0);
    vBase.fillWithValue(1.0);
    vAlt.fillWithValue(1.0);

    // Make the always-masked kv=2 position very different in vAlt
    vAlt.setHostValue(999.0, 0, 0, 2, 0);
    vAlt.setHostValue(999.0, 0, 0, 2, 1);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, vBase, oBase, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));
    CpuFpReferenceSdpa::forward(
        q, k, vAlt, oAlt, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));

    // Outputs must be identical since kv=2 is always masked out
    const double tol = 1e-6;
    for(int64_t sq = 0; sq < 2; ++sq)
    {
        for(int64_t dv = 0; dv < 2; ++dv)
        {
            EXPECT_NEAR(oBase.getHostValue(std::vector<int64_t>{0, 0, sq, dv}),
                        oAlt.getHostValue(std::vector<int64_t>{0, 0, sq, dv}),
                        tol);
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-type smoke test
// ---------------------------------------------------------------------------

using TypesSdpaFwd
    = ::testing::Types<TypePair<float, float>, TypePair<half, float>, TypePair<bfloat16, float>>;

template <class T>
class CpuFpReferenceSdpaFwd : public ::testing::Test
{
};

TYPED_TEST_SUITE(CpuFpReferenceSdpaFwd, TypesSdpaFwd, );

TYPED_TEST(CpuFpReferenceSdpaFwd, BasicFwd)
{
    using InT = typename TypeParam::First;

    // Uniform Q/K/V: all dot products are equal → uniform softmax → O = V_val
    Tensor<InT> q({1, 2, 4, 8});
    Tensor<InT> k({1, 2, 4, 8});
    Tensor<InT> v({1, 2, 4, 8});
    Tensor<InT> o({1, 2, 4, 8});

    q.fillWithValue(safeTestTypeCast<InT>(0.1f));
    k.fillWithValue(safeTestTypeCast<InT>(0.1f));

    const float vVal = 0.5f;
    v.fillWithValue(safeTestTypeCast<InT>(vVal));

    CpuFpReferenceSdpa::forward(q, k, v, o);

    // With uniform scores, softmax gives equal weights 1/Skv for each kv token.
    // With uniform V = vVal, O = sum_skv(1/Skv * vVal) = vVal.
    // Use a generous tolerance to accommodate half/bfloat16 precision limits.
    const float tol = 0.05f;
    EXPECT_NEAR(static_cast<float>(o.getHostValue(0, 0, 0, 0)), vVal, tol);
    EXPECT_NEAR(static_cast<float>(o.getHostValue(0, 1, 3, 7)), vVal, tol);
}

// ---------------------------------------------------------------------------
// LSE (Log-Sum-Exp) Output Tests
// ---------------------------------------------------------------------------

TEST(TestCpuFpReferenceSdpaFp64, LseOutputMatchesFormula)
{
    // Small controlled input: [B=1, H=1, Sq=2, Skv=2, D=2, Dv=2]
    // Use one-hot Q/K for known scores, then verify LSE = maxVal + log(sumExp)

    Tensor<double> q({1, 1, 2, 2});
    Tensor<double> k({1, 1, 2, 2});
    Tensor<double> v({1, 1, 2, 2});
    Tensor<double> o({1, 1, 2, 2});
    Tensor<float> lse({1, 1, 2, 1});

    q.fillWithValue(0.0);
    k.fillWithValue(0.0);

    // One-hot pattern: Q[0,0,0,:] = [1,0], Q[0,0,1,:] = [0,1]
    q.setHostValue(1.0, 0, 0, 0, 0);
    q.setHostValue(1.0, 0, 0, 1, 1);

    // K[0,0,0,:] = [1,0], K[0,0,1,:] = [0,1]
    k.setHostValue(1.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 1, 1);

    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(2.0, 0, 0, 0, 1);
    v.setHostValue(3.0, 0, 0, 1, 0);
    v.setHostValue(4.0, 0, 0, 1, 1);

    const hipdnn_data_sdk::utilities::TensorBase<double>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<double, double, double, double, double>(
        q, k, v, o, SdpaFwdOptions<double>{}.setMask(noMask).setLse(&lse));

    // Manually compute expected LSE
    const float scale = 1.0f; // no attention scale given

    // For sq=0: dot products are [1,0] → scores = [scale, 0]
    const float maxVal0 = scale;
    const float sumExp0 = std::exp(scale - maxVal0) + std::exp(0.0f - maxVal0);
    const float expectedLse0 = maxVal0 + std::log(sumExp0);

    EXPECT_NEAR(lse.getHostValue(0, 0, 0, 0), expectedLse0, 1e-5f);

    // For sq=1: dot products are [0,1] → scores = [0, scale]
    const float maxVal1 = scale;
    const float sumExp1 = std::exp(0.0f - maxVal1) + std::exp(scale - maxVal1);
    const float expectedLse1 = maxVal1 + std::log(sumExp1);

    EXPECT_NEAR(lse.getHostValue(0, 0, 1, 0), expectedLse1, 1e-5f);
}

TYPED_TEST(CpuFpReferenceSdpaFwd, LseAlwaysFloatType)
{
    // Verify: LSE is always float, even when inputs are half/bfloat16
    using InT = typename TypeParam::First;

    Tensor<InT> q({1, 2, 4, 8});
    Tensor<InT> k({1, 2, 4, 8});
    Tensor<InT> v({1, 2, 4, 8});
    Tensor<InT> o({1, 2, 4, 8});
    Tensor<float> lse({1, 2, 4, 1});

    q.fillWithRandomValues(safeTestTypeCast<InT>(-1.0f), safeTestTypeCast<InT>(1.0f), 100);
    k.fillWithRandomValues(safeTestTypeCast<InT>(-1.0f), safeTestTypeCast<InT>(1.0f), 101);
    v.fillWithRandomValues(safeTestTypeCast<InT>(-1.0f), safeTestTypeCast<InT>(1.0f), 102);

    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setLse(&lse));

    // LSE values should be reasonable (not NaN, not inf for non-masked rows)
    for(int b = 0; b < 1; ++b)
    {
        for(int h = 0; h < 2; ++h)
        {
            for(int sq = 0; sq < 4; ++sq)
            {
                const float lseVal = lse.getHostValue(b, h, sq, 0);
                EXPECT_FALSE(std::isnan(lseVal)) << "NaN at [" << b << "," << h << "," << sq << "]";
                // LSE typically in range [-10, 10] for random inputs with default scale
                EXPECT_GT(lseVal, -20.0f)
                    << "Unexpectedly small LSE at [" << b << "," << h << "," << sq << "]";
                EXPECT_LT(lseVal, 20.0f)
                    << "Unexpectedly large LSE at [" << b << "," << h << "," << sq << "]";
            }
        }
    }
}

TEST(TestCpuFpReferenceSdpaFp64, LseWithMultipleBatchHeads)
{
    // Verify: LSE computed correctly for B > 1, H > 1

    Tensor<double> q({2, 4, 16, 32});
    Tensor<double> k({2, 4, 16, 32});
    Tensor<double> v({2, 4, 16, 32});
    Tensor<double> o({2, 4, 16, 32});
    Tensor<float> lse({2, 4, 16, 1});

    q.fillWithRandomValues(-1.0, 1.0, 200);
    k.fillWithRandomValues(-1.0, 1.0, 201);
    v.fillWithRandomValues(-1.0, 1.0, 202);

    const hipdnn_data_sdk::utilities::TensorBase<double>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<double, double, double, double, double>(
        q, k, v, o, SdpaFwdOptions<double>{}.setMask(noMask).setLse(&lse));

    // Verify all LSE values are reasonable (no NaN, finite)
    for(int b = 0; b < 2; ++b)
    {
        for(int h = 0; h < 4; ++h)
        {
            for(int sq = 0; sq < 16; ++sq)
            {
                const float lseVal = lse.getHostValue(b, h, sq, 0);
                EXPECT_TRUE(std::isfinite(lseVal))
                    << "LSE not finite at [" << b << "," << h << "," << sq << "]";
            }
        }
    }
}

TEST(TestCpuFpReferenceSdpaFp64, LseWithCausalMask)
{
    // [B=1, H=1, Sq=4, Skv=4]
    // Causal mask: sq=0 sees 1 position, sq=1 sees 2, sq=2 sees 3, sq=3 sees 4

    Tensor<double> q({1, 1, 4, 8});
    Tensor<double> k({1, 1, 4, 8});
    Tensor<double> v({1, 1, 4, 8});
    Tensor<double> o({1, 1, 4, 8});
    Tensor<float> lse({1, 1, 4, 1});

    q.fillWithValue(1.0);
    k.fillWithValue(1.0);
    v.fillWithValue(1.0);

    const hipdnn_data_sdk::utilities::TensorBase<double>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<double, double, double, double, double>(
        q, k, v, o, SdpaFwdOptions<double>{}.setMask(noMask).setBand(-1, 0, true).setLse(&lse));

    // With uniform Q/K and causal mask:
    // sq=0: 1 valid position → smaller sumExp → smaller LSE
    // sq=3: 4 valid positions → larger sumExp → larger LSE
    // LSE should increase monotonically as sq increases

    const float lse0 = lse.getHostValue(0, 0, 0, 0);
    const float lse1 = lse.getHostValue(0, 0, 1, 0);
    const float lse2 = lse.getHostValue(0, 0, 2, 0);
    const float lse3 = lse.getHostValue(0, 0, 3, 0);

    EXPECT_LT(lse0, lse1) << "LSE should increase with more unmasked positions";
    EXPECT_LT(lse1, lse2);
    EXPECT_LT(lse2, lse3);
}

TEST(TestCpuFpReferenceSdpaFp64, LseWithFullyMaskedRow)
{
    // Edge case: All scores masked to -inf
    // LSE should be -inf (mathematically correct: log(0) = -inf)

    Tensor<double> q({1, 1, 2, 2});
    Tensor<double> k({1, 1, 2, 2});
    Tensor<double> v({1, 1, 2, 2});
    Tensor<double> o({1, 1, 2, 2});
    Tensor<float> lse({1, 1, 2, 1});

    q.fillWithValue(1.0);
    k.fillWithValue(1.0);
    v.fillWithValue(1.0);

    // Create additive mask that blocks ALL positions for sq=0
    Tensor<float> mask({2, 2});
    mask.fillWithValue(-std::numeric_limits<float>::infinity());

    // But allow sq=1 to see all positions
    mask.setHostValue(0.0f, 1, 0);
    mask.setHostValue(0.0f, 1, 1);

    const hipdnn_data_sdk::utilities::TensorBase<float>* maskPtr = &mask;
    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(maskPtr).setLse(&lse));

    // sq=0: all masked → O = 0 and LSE = -inf, never NaN (cuDNN contract, register SEM-010)
    const float lse0 = lse.getHostValue(0, 0, 0, 0);
    EXPECT_TRUE(std::isinf(lse0) && lse0 < 0)
        << "LSE should be -inf for fully masked row, got: " << lse0;
    EXPECT_EQ(o.getHostValue(0, 0, 0, 0), 0.0);
    EXPECT_EQ(o.getHostValue(0, 0, 0, 1), 0.0);

    // sq=1: normal → LSE finite
    const float lse1 = lse.getHostValue(0, 0, 1, 0);
    EXPECT_TRUE(std::isfinite(lse1)) << "LSE should be finite for normal row";
}

TEST(TestCpuFpReferenceSdpaFp64, LseWithAdditiveMask)
{
    // Verify: LSE accounts for additive mask contributions

    Tensor<double> q({1, 1, 2, 2});
    Tensor<double> k({1, 1, 2, 2});
    Tensor<double> v({1, 1, 2, 2});
    Tensor<double> o1({1, 1, 2, 2});
    Tensor<double> o2({1, 1, 2, 2});
    Tensor<float> lse1({1, 1, 2, 1});
    Tensor<float> lse2({1, 1, 2, 1});

    // One-hot Q/K for predictable scores
    q.fillWithValue(0.0);
    k.fillWithValue(0.0);
    q.setHostValue(1.0, 0, 0, 0, 0);
    q.setHostValue(1.0, 0, 0, 1, 1);
    k.setHostValue(1.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 1, 1);
    v.fillWithValue(1.0);

    // Forward without mask
    const hipdnn_data_sdk::utilities::TensorBase<double>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<double, double, double, double, double>(
        q, k, v, o1, SdpaFwdOptions<double>{}.setMask(noMask).setLse(&lse1));

    // Forward with mask that suppresses one position
    Tensor<float> mask({2, 2});
    mask.fillWithValue(0.0f);
    mask.setHostValue(-1e4f, 0, 1); // Block skv=1 for sq=0

    CpuFpReferenceSdpa::forward(q, k, v, o2, SdpaFwdOptions<float>{}.setMask(&mask).setLse(&lse2));

    // LSE should differ between masked and unmasked cases
    const float lseNomask = lse1.getHostValue(0, 0, 0, 0);
    const float lseWithmask = lse2.getHostValue(0, 0, 0, 0);

    EXPECT_NE(lseNomask, lseWithmask) << "LSE should change with additive mask";

    // With mask blocking skv=1, LSE should be lower (fewer effective positions)
    EXPECT_LT(lseWithmask, lseNomask) << "LSE should decrease when positions are masked";
}

TEST(TestCpuFpReferenceSdpaFp64, LseWrongRank)
{
    Tensor<double> q({1, 1, 2, 2});
    Tensor<double> k({1, 1, 2, 2});
    Tensor<double> v({1, 1, 2, 2});
    Tensor<double> o({1, 1, 2, 2});

    // Wrong rank: rank-3 instead of rank-4
    Tensor<float> lseWrong({1, 1, 2});

    EXPECT_THROW(
        {
            q.fillWithValue(1.0);
            k.fillWithValue(1.0);
            v.fillWithValue(1.0);
            const hipdnn_data_sdk::utilities::TensorBase<double>* noMask = nullptr;
            (CpuFpReferenceSdpa::forward<double, double, double, double, double>(
                q, k, v, o, SdpaFwdOptions<double>{}.setMask(noMask).setLse(&lseWrong)));
        },
        std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaFp64, LseWrongShape)
{
    Tensor<double> q({2, 4, 16, 32});
    Tensor<double> k({2, 4, 16, 32});
    Tensor<double> v({2, 4, 16, 32});
    Tensor<double> o({2, 4, 16, 32});

    // Wrong shape: [2, 4, 8, 1] instead of [2, 4, 16, 1]
    Tensor<float> lseWrong({2, 4, 8, 1});

    EXPECT_THROW(
        {
            q.fillWithRandomValues(-1.0, 1.0, 42);
            k.fillWithRandomValues(-1.0, 1.0, 43);
            v.fillWithRandomValues(-1.0, 1.0, 44);
            const hipdnn_data_sdk::utilities::TensorBase<double>* noMask = nullptr;
            (CpuFpReferenceSdpa::forward<double, double, double, double, double>(
                q, k, v, o, SdpaFwdOptions<double>{}.setMask(noMask).setLse(&lseWrong)));
        },
        std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaFp64, LseMismatchedBatch)
{
    Tensor<double> q({2, 1, 4, 8});
    Tensor<double> k({2, 1, 4, 8});
    Tensor<double> v({2, 1, 4, 8});
    Tensor<double> o({2, 1, 4, 8});

    // Wrong batch: [1, 1, 4, 1] instead of [2, 1, 4, 1]
    Tensor<float> lseWrong({1, 1, 4, 1});

    EXPECT_THROW(
        {
            q.fillWithRandomValues(-1.0, 1.0, 50);
            k.fillWithRandomValues(-1.0, 1.0, 51);
            v.fillWithRandomValues(-1.0, 1.0, 52);
            const hipdnn_data_sdk::utilities::TensorBase<double>* noMask = nullptr;
            (CpuFpReferenceSdpa::forward<double, double, double, double, double>(
                q, k, v, o, SdpaFwdOptions<double>{}.setMask(noMask).setLse(&lseWrong)));
        },
        std::invalid_argument);
}

// The mask right-aligns to [B, H, Sq, Skv] = [1, 2, 3, 5]: every dim equals its score dim or is
// 1, and the rank is 1-4. Anything else is rejected before any row runs.
TEST(TestCpuFpReferenceSdpaFp64, AttnMaskWrongShapeThrows)
{
    Tensor<double> q({1, 2, 3, 4});
    Tensor<double> k({1, 2, 5, 4});
    Tensor<double> v({1, 2, 5, 4});
    Tensor<double> o({1, 2, 3, 4});
    q.fillWithRandomValues(-1.0, 1.0, 60);
    k.fillWithRandomValues(-1.0, 1.0, 61);
    v.fillWithRandomValues(-1.0, 1.0, 62);

    Tensor<float> wrongKv({3, 6}); // Skv + 1
    Tensor<float> wrongHeads({1, 3, 3, 5}); // H = 3 neither matches 2 nor broadcasts
    Tensor<float> wrongSq({1, 2, 4, 5}); // Sq + 1, neither 3 nor 1
    Tensor<float> rankFive({1, 1, 2, 3, 5});
    for(const auto* mask : {&wrongKv, &wrongHeads, &wrongSq, &rankFive})
    {
        try
        {
            CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(mask));
            ADD_FAILURE() << "expected std::invalid_argument";
        }
        catch(const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("attnMask"), std::string::npos) << e.what();
        }
    }

    Tensor<float> broadcastSq({2, 1, 5}); // [H, 1, Skv]
    broadcastSq.fillWithValue(0.0f);
    EXPECT_NO_THROW(
        CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(&broadcastSq)));
}

// A rank-0 mask has no dim to right-align, so it is rejected like any other bad shape.
TEST(TestCpuFpReferenceSdpaFp64, AttnMaskRankZeroThrows)
{
    Tensor<double> q({1, 2, 3, 4});
    Tensor<double> k({1, 2, 5, 4});
    Tensor<double> v({1, 2, 5, 4});
    Tensor<double> o({1, 2, 3, 4});
    q.fillWithRandomValues(-1.0, 1.0, 63);
    k.fillWithRandomValues(-1.0, 1.0, 64);
    v.fillWithRandomValues(-1.0, 1.0, 65);

    Tensor<float> rankZero(std::vector<int64_t>{});
    ASSERT_TRUE(rankZero.dims().empty());
    try
    {
        CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(&rankZero));
        ADD_FAILURE() << "expected std::invalid_argument";
    }
    catch(const std::invalid_argument& e)
    {
        EXPECT_NE(std::string(e.what()).find("attnMask"), std::string::npos) << e.what();
    }
}

namespace
{

// A token-major [B, H, S, D] ragged tensor with every batch at full length S over a backing store
// it owns, so it differs from a dense operand of the same dims only in being ragged: a reference
// that misses the ragged check reads it in bounds and fails by not throwing.
template <typename T>
class FullLengthRagged
{
public:
    FullLengthRagged(const std::vector<int64_t>& dims, T fill)
        : _backing(static_cast<size_t>(dims[0] * dims[1] * dims[2] * dims[3]), fill)
        , _tensor(_backing.data(),
                  dims,
                  raggedStrides(dims),
                  SDPA_SEQ_AXIS,
                  makeRaggedOffsetAux(
                      cumTokens(std::vector<int64_t>(static_cast<size_t>(dims[0]), dims[2])),
                      raggedHeads(dims) * dims[3]))
    {
    }

    ShallowRaggedTensor<T>& get()
    {
        return _tensor;
    }

private:
    std::vector<T> _backing;
    ShallowRaggedTensor<T> _tensor;
};

// Expects `run` to throw std::runtime_error naming the ragged operand `name`.
template <typename Run>
void expectRaggedRejection(const Run& run, const std::string& name)
{
    try
    {
        run();
        ADD_FAILURE() << "expected std::runtime_error for ragged " << name;
    }
    catch(const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("ragged " + name + " tensor"), std::string::npos)
            << e.what();
    }
    catch(const std::exception& e)
    {
        ADD_FAILURE() << "expected std::runtime_error for ragged " << name << ", got: " << e.what();
    }
}

// One operand slot of a reference call: `run` calls it with a ragged tensor in slot `name` and
// every other operand dense and valid.
struct RaggedSlot
{
    std::string name;
    std::function<void()> run;
};

void expectEachSlotRejected(const std::vector<RaggedSlot>& slots)
{
    for(const auto& slot : slots)
    {
        SCOPED_TRACE("ragged slot " + slot.name);
        expectRaggedRejection(slot.run, slot.name);
    }
}

} // namespace

// The dense reference addresses each batch as a full [H, S, D] block, so a ragged tensor in any
// operand slot, required or optional, is rejected before any other check of that operand.
TEST(TestCpuFpReferenceSdpa, DenseForwardRejectsRaggedOperandInEverySlot)
{
    const std::vector<int64_t> dims{2, 1, 4, 8};
    const std::vector<int64_t> scoreDims{2, 1, 4, 4};
    const std::vector<int64_t> statDims{2, 1, 4, 1};
    const std::vector<int64_t> perBatchDims{2, 1, 1, 1};
    const std::vector<int64_t> scalarDims{1, 1, 1, 1};
    Tensor<float> q(dims);
    Tensor<float> k(dims);
    Tensor<float> v(dims);
    Tensor<float> o(dims);
    for(auto* t : {&q, &k, &v})
    {
        t->fillWithValue(0.5f);
    }

    // Each ragged tensor has the shape its slot takes: seq_len is [B, 1, 1, 1], the block mask
    // is [B, H, ceil(Sq / 128), ceil(ceil(Skv / 128) / 8)], and the sink, descales and amax are
    // one element.
    FullLengthRagged<float> raggedQkvo(dims, 0.5f);
    FullLengthRagged<float> raggedScores(scoreDims, 1.0f);
    FullLengthRagged<float> raggedStats(statDims, 0.0f);
    FullLengthRagged<int32_t> raggedSeqLen(perBatchDims, 4);
    FullLengthRagged<uint8_t> raggedBlockMask(perBatchDims, 1);
    FullLengthRagged<float> raggedScalar(scalarDims, 1.0f);

    const auto forward = [&](const SdpaFwdOptions<float>& options) {
        CpuFpReferenceSdpa::forward(q, k, v, o, options);
    };
    expectEachSlotRejected({
        {"q", [&] { CpuFpReferenceSdpa::forward(raggedQkvo.get(), k, v, o); }},
        {"k", [&] { CpuFpReferenceSdpa::forward(q, raggedQkvo.get(), v, o); }},
        {"v", [&] { CpuFpReferenceSdpa::forward(q, k, raggedQkvo.get(), o); }},
        {"o", [&] { CpuFpReferenceSdpa::forward(q, k, v, raggedQkvo.get()); }},
        {"attnMask", [&] { forward(SdpaFwdOptions<float>{}.setMask(&raggedScores.get())); }},
        {"seqLenQ",
         [&] { forward(SdpaFwdOptions<float>{}.setSeqLens(&raggedSeqLen.get(), nullptr)); }},
        {"seqLenKv",
         [&] { forward(SdpaFwdOptions<float>{}.setSeqLens(nullptr, &raggedSeqLen.get())); }},
        {"sinkToken", [&] { forward(SdpaFwdOptions<float>{}.setSink(&raggedScalar.get())); }},
        {"dropoutMask",
         [&] { forward(SdpaFwdOptions<float>{}.setDropout(&raggedScores.get(), 1.0f)); }},
        {"blockMask",
         [&] { forward(SdpaFwdOptions<float>{}.setBlockMask(&raggedBlockMask.get())); }},
        {"lse", [&] { forward(SdpaFwdOptions<float>{}.setLse(&raggedStats.get())); }},
        {"rowMax",
         [&] { forward(SdpaFwdOptions<float>{}.setRowStats(&raggedStats.get(), nullptr)); }},
        {"rowSumExp",
         [&] { forward(SdpaFwdOptions<float>{}.setRowStats(nullptr, &raggedStats.get())); }},
        {"descaleQ",
         [&] {
             forward(SdpaFwdOptions<float>{}.setDescales(&raggedScalar.get(), nullptr, nullptr));
         }},
        {"descaleK",
         [&] {
             forward(SdpaFwdOptions<float>{}.setDescales(nullptr, &raggedScalar.get(), nullptr));
         }},
        {"descaleV",
         [&] {
             forward(SdpaFwdOptions<float>{}.setDescales(nullptr, nullptr, &raggedScalar.get()));
         }},
        {"amaxS", [&] { forward(SdpaFwdOptions<float>{}.setAmax(&raggedScalar.get(), nullptr)); }},
        {"amaxO", [&] { forward(SdpaFwdOptions<float>{}.setAmax(nullptr, &raggedScalar.get())); }},
    });
}

TEST(TestCpuFpReferenceSdpa, DenseBackwardRejectsRaggedOperandInEverySlot)
{
    const std::vector<int64_t> dims{2, 1, 4, 8};
    const std::vector<int64_t> scoreDims{2, 1, 4, 4};
    const std::vector<int64_t> statDims{2, 1, 4, 1};
    const std::vector<int64_t> perBatchDims{2, 1, 1, 1};
    const std::vector<int64_t> sinkDims{1, 1, 1, 1};
    Tensor<float> q(dims);
    Tensor<float> k(dims);
    Tensor<float> v(dims);
    Tensor<float> o(dims);
    Tensor<float> dO(dims);
    Tensor<float> dQ(dims);
    Tensor<float> dK(dims);
    Tensor<float> dV(dims);
    for(auto* t : {&q, &k, &v, &o, &dO})
    {
        t->fillWithValue(0.5f);
    }
    // dBias requires a mask of its shape, and dSink requires a sink.
    Tensor<float> mask(scoreDims);
    mask.fillWithValue(0.0f);
    Tensor<float> sink(sinkDims);
    sink.fillWithValue(0.0f);

    FullLengthRagged<float> raggedQkvo(dims, 0.5f);
    FullLengthRagged<float> raggedScores(scoreDims, 1.0f);
    FullLengthRagged<float> raggedStats(statDims, 0.0f);
    FullLengthRagged<int32_t> raggedSeqLen(perBatchDims, 4);
    FullLengthRagged<float> raggedSink(sinkDims, 0.0f);

    const auto backward = [&](const SdpaBwdOptions<float>& options) {
        CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV, options);
    };
    expectEachSlotRejected({
        {"q", [&] { CpuFpReferenceSdpa::backward(raggedQkvo.get(), k, v, o, dO, dQ, dK, dV); }},
        {"k", [&] { CpuFpReferenceSdpa::backward(q, raggedQkvo.get(), v, o, dO, dQ, dK, dV); }},
        {"v", [&] { CpuFpReferenceSdpa::backward(q, k, raggedQkvo.get(), o, dO, dQ, dK, dV); }},
        {"o", [&] { CpuFpReferenceSdpa::backward(q, k, v, raggedQkvo.get(), dO, dQ, dK, dV); }},
        {"dO", [&] { CpuFpReferenceSdpa::backward(q, k, v, o, raggedQkvo.get(), dQ, dK, dV); }},
        {"dQ", [&] { CpuFpReferenceSdpa::backward(q, k, v, o, dO, raggedQkvo.get(), dK, dV); }},
        {"dK", [&] { CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, raggedQkvo.get(), dV); }},
        {"dV", [&] { CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, raggedQkvo.get()); }},
        {"lse", [&] { backward(SdpaBwdOptions<float>{}.setLse(&raggedStats.get())); }},
        {"attnMask", [&] { backward(SdpaBwdOptions<float>{}.setMask(&raggedScores.get())); }},
        {"dBias",
         [&] { backward(SdpaBwdOptions<float>{}.setMask(&mask).setDBias(&raggedScores.get())); }},
        {"seqLenQ",
         [&] { backward(SdpaBwdOptions<float>{}.setSeqLens(&raggedSeqLen.get(), nullptr)); }},
        {"seqLenKv",
         [&] { backward(SdpaBwdOptions<float>{}.setSeqLens(nullptr, &raggedSeqLen.get())); }},
        {"dropoutMask",
         [&] { backward(SdpaBwdOptions<float>{}.setDropout(&raggedScores.get(), 1.0f, 1.0f)); }},
        {"sinkToken",
         [&] { backward(SdpaBwdOptions<float>{}.setSink(&raggedSink.get(), nullptr)); }},
        {"dSink", [&] { backward(SdpaBwdOptions<float>{}.setSink(&sink, &raggedSink.get())); }},
    });
}

// gatherPagedKv addresses the container, the page table and seq_len_kv as dense tensors, so a
// ragged tensor in any of them is rejected before its contents are read.
TEST(TestCpuFpReferenceSdpa, PagedGatherRejectsRaggedOperandInEverySlot)
{
    // Two blocks of four slots; batch 0 reads five keys and every table entry names block 0.
    const std::vector<int64_t> containerDims{2, 1, 4, 2};
    const std::vector<int64_t> pageTableDims{1, 1, 2, 1};
    const std::vector<int64_t> seqLenDims{1, 1, 1, 1};
    const int64_t maxSeqKv = 8;
    Tensor<float> container(containerDims);
    container.fillWithValue(1.0f);
    Tensor<int32_t> pageTable(pageTableDims);
    pageTable.fillWithValue(0);
    Tensor<int32_t> seqLenKv(seqLenDims);
    seqLenKv.fillWithValue(5);

    FullLengthRagged<float> raggedContainer(containerDims, 1.0f);
    FullLengthRagged<int32_t> raggedPageTable(pageTableDims, 0);
    FullLengthRagged<int32_t> raggedSeqLenKv(seqLenDims, 5);

    expectEachSlotRejected({
        {"container",
         [&] {
             (void)CpuFpReferenceSdpa::gatherPagedKv(
                 raggedContainer.get(), pageTable, seqLenKv, maxSeqKv);
         }},
        {"pageTable",
         [&] {
             (void)CpuFpReferenceSdpa::gatherPagedKv(
                 container, raggedPageTable.get(), seqLenKv, maxSeqKv);
         }},
        {"seqLenKv",
         [&] {
             (void)CpuFpReferenceSdpa::gatherPagedKv(
                 container, pageTable, raggedSeqLenKv.get(), maxSeqKv);
         }},
    });
}

TEST(TestCpuFpReferenceSdpaFp64, LseWithGqa)
{
    // GQA: H=8, HkV=2 (headsPerKvHead = 4)
    // Verify: LSE computed correctly despite K/V head sharing

    Tensor<double> q({1, 8, 16, 32});
    Tensor<double> k({1, 2, 16, 32});
    Tensor<double> v({1, 2, 16, 32});
    Tensor<double> o({1, 8, 16, 32});
    Tensor<float> lse({1, 8, 16, 1});

    q.fillWithRandomValues(-1.0, 1.0, 300);
    k.fillWithRandomValues(-1.0, 1.0, 301);
    v.fillWithRandomValues(-1.0, 1.0, 302);

    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setLse(&lse));

    // All LSE values should be reasonable
    for(int h = 0; h < 8; ++h)
    {
        for(int sq = 0; sq < 16; ++sq)
        {
            const float lseVal = lse.getHostValue(0, h, sq, 0);
            EXPECT_TRUE(std::isfinite(lseVal)) << "LSE not finite at h=" << h << ", sq=" << sq;
            EXPECT_GT(lseVal, -20.0f);
            EXPECT_LT(lseVal, 20.0f);
        }
    }

    // Different Q heads using same KV head should have different LSE
    // (because Q differs, even though K/V are shared)
    const float lseH0 = lse.getHostValue(0, 0, 0, 0);
    const float lseH1 = lse.getHostValue(0, 1, 0, 0);

    // With random Q, LSE should almost certainly differ
    EXPECT_NE(lseH0, lseH1) << "LSE should differ for different Q heads even with shared KV";
}

// ---------------------------------------------------------------------------
// Backward pass tests
//
// These tests use Fp32 (unlike forward tests which use Fp64) because the GPU
// backward kernels (AITER/Flash Attention) only support fp16/bf16 input/output
// with fp32 internal compute precision. The CPU reference backward tests use
// Fp32 to match the actual kernel compute precision.
// ---------------------------------------------------------------------------

TEST(TestCpuFpReferenceSdpaBwdFp32, BackwardSanity)
{
    // Hand-verified backward pass with small deterministic inputs.
    // [B=1, H=1, Sq=2, Skv=2, D=2, Dv=2]
    //
    // Q = [[1,0],[0,1]]  K = [[1,0],[0,1]]  V = [[1,2],[3,4]]  dO = [[1,1],[1,1]]
    // scale = 1.0 (none given)
    //
    // By symmetry of Q and K (identity matrices), the softmax probabilities
    // for sq=0 are [pH, pL] and for sq=1 are [pL, pH], where:
    //   pH = exp(scale) / (exp(scale) + 1)   (probability of the matching key)
    //   pL = 1 / (exp(scale) + 1)            (probability of the non-matching key)
    //
    // With dO = ones, dP[sq,skv] = sum(V[skv,:]) = [3, 7].
    // dS[sq,skv] = P[sq,skv] * (dP[sq,skv] - D[sq]) simplifies to:
    //   dS[*,matching] = -4*pH*pL,  dS[*,non-matching] = +4*pH*pL
    //
    // Expected gradients (c = 4*pH*pL*scale):
    //   dQ = [[-c, c], [-c, c]]
    //   dK = [[-c, -c], [c, c]]
    //   dV = [[1, 1], [1, 1]]
    Tensor<float> q({1, 1, 2, 2});
    Tensor<float> k({1, 1, 2, 2});
    Tensor<float> v({1, 1, 2, 2});
    Tensor<float> o({1, 1, 2, 2});
    Tensor<float> dO({1, 1, 2, 2});
    Tensor<float> dQ({1, 1, 2, 2});
    Tensor<float> dK({1, 1, 2, 2});
    Tensor<float> dV({1, 1, 2, 2});

    q.fillWithValue(0.0f);
    k.fillWithValue(0.0f);
    v.fillWithValue(0.0f);

    q.setHostValue(1.0f, 0, 0, 0, 0);
    q.setHostValue(1.0f, 0, 0, 1, 1);
    k.setHostValue(1.0f, 0, 0, 0, 0);
    k.setHostValue(1.0f, 0, 0, 1, 1);
    v.setHostValue(1.0f, 0, 0, 0, 0);
    v.setHostValue(2.0f, 0, 0, 0, 1);
    v.setHostValue(3.0f, 0, 0, 1, 0);
    v.setHostValue(4.0f, 0, 0, 1, 1);

    dO.fillWithValue(1.0f);

    // Forward pass
    CpuFpReferenceSdpa::forward(q, k, v, o);

    // Backward pass
    CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV);

    // Compute expected values
    const float scale = 1.0f; // no attention scale given
    const float eS = std::exp(scale);
    const float pH = eS / (eS + 1.0f);
    const float pL = 1.0f / (eS + 1.0f);
    const float c = 4.0f * pH * pL * scale;
    const float tol = 1e-5f;

    // dQ = [[-c, c], [-c, c]]
    EXPECT_NEAR(dQ.getHostValue(0, 0, 0, 0), -c, tol);
    EXPECT_NEAR(dQ.getHostValue(0, 0, 0, 1), c, tol);
    EXPECT_NEAR(dQ.getHostValue(0, 0, 1, 0), -c, tol);
    EXPECT_NEAR(dQ.getHostValue(0, 0, 1, 1), c, tol);

    // dK = [[-c, -c], [c, c]]
    EXPECT_NEAR(dK.getHostValue(0, 0, 0, 0), -c, tol);
    EXPECT_NEAR(dK.getHostValue(0, 0, 0, 1), -c, tol);
    EXPECT_NEAR(dK.getHostValue(0, 0, 1, 0), c, tol);
    EXPECT_NEAR(dK.getHostValue(0, 0, 1, 1), c, tol);

    // dV = [[1, 1], [1, 1]]  (P columns sum to 1 by softmax symmetry)
    EXPECT_NEAR(dV.getHostValue(0, 0, 0, 0), 1.0f, tol);
    EXPECT_NEAR(dV.getHostValue(0, 0, 0, 1), 1.0f, tol);
    EXPECT_NEAR(dV.getHostValue(0, 0, 1, 0), 1.0f, tol);
    EXPECT_NEAR(dV.getHostValue(0, 0, 1, 1), 1.0f, tol);
}

TEST(TestCpuFpReferenceSdpaBwdFp32, BackwardMHA)
{
    // Test Multi-Head Attention (H_q == H_kv)
    // [B=1, H=2, Sq=4, Skv=4, D=8, Dv=8]
    Tensor<float> q({1, 2, 4, 8});
    Tensor<float> k({1, 2, 4, 8});
    Tensor<float> v({1, 2, 4, 8});
    Tensor<float> o({1, 2, 4, 8});
    Tensor<float> dO({1, 2, 4, 8});
    Tensor<float> dQ({1, 2, 4, 8});
    Tensor<float> dK({1, 2, 4, 8});
    Tensor<float> dV({1, 2, 4, 8});

    q.fillWithRandomValues(-1.0f, 1.0f, 100);
    k.fillWithRandomValues(-1.0f, 1.0f, 101);
    v.fillWithRandomValues(-1.0f, 1.0f, 102);
    dO.fillWithRandomValues(-1.0f, 1.0f, 103);

    // Forward pass
    CpuFpReferenceSdpa::forward(q, k, v, o);

    // Backward pass
    CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV);

    // Check gradients are finite
    for(int h = 0; h < 2; ++h)
    {
        for(int sq = 0; sq < 4; ++sq)
        {
            for(int d = 0; d < 8; ++d)
            {
                EXPECT_TRUE(std::isfinite(dQ.getHostValue(0, h, sq, d)))
                    << "dQ not finite at h=" << h << ", sq=" << sq << ", d=" << d;
                EXPECT_TRUE(std::isfinite(dK.getHostValue(0, h, sq, d)))
                    << "dK not finite at h=" << h << ", sq=" << sq << ", d=" << d;
                EXPECT_TRUE(std::isfinite(dV.getHostValue(0, h, sq, d)))
                    << "dV not finite at h=" << h << ", sq=" << sq << ", d=" << d;
            }
        }
    }
}

TEST(TestCpuFpReferenceSdpaBwdFp32, BackwardGQA)
{
    // Test Grouped Query Attention (H_q = 4, H_kv = 1)
    // [B=1, H_q=4, H_kv=1, Sq=4, Skv=4, D=8, Dv=8]
    Tensor<float> q({1, 4, 4, 8});
    Tensor<float> k({1, 1, 4, 8});
    Tensor<float> v({1, 1, 4, 8});
    Tensor<float> o({1, 4, 4, 8});
    Tensor<float> dO({1, 4, 4, 8});
    Tensor<float> dQ({1, 4, 4, 8});
    Tensor<float> dK({1, 1, 4, 8});
    Tensor<float> dV({1, 1, 4, 8});

    q.fillWithRandomValues(-1.0f, 1.0f, 200);
    k.fillWithRandomValues(-1.0f, 1.0f, 201);
    v.fillWithRandomValues(-1.0f, 1.0f, 202);
    dO.fillWithRandomValues(-1.0f, 1.0f, 203);

    // Forward pass
    CpuFpReferenceSdpa::forward(q, k, v, o);

    // Backward pass (should handle GQA accumulation correctly)
    CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV);

    // Check gradients are finite
    for(int h = 0; h < 4; ++h)
    {
        for(int sq = 0; sq < 4; ++sq)
        {
            for(int d = 0; d < 8; ++d)
            {
                EXPECT_TRUE(std::isfinite(dQ.getHostValue(0, h, sq, d)))
                    << "dQ not finite at h=" << h << ", sq=" << sq << ", d=" << d;
            }
        }
    }
    for(int sq = 0; sq < 4; ++sq)
    {
        for(int d = 0; d < 8; ++d)
        {
            EXPECT_TRUE(std::isfinite(dK.getHostValue(0, 0, sq, d)))
                << "dK not finite at sq=" << sq << ", d=" << d;
            EXPECT_TRUE(std::isfinite(dV.getHostValue(0, 0, sq, d)))
                << "dV not finite at sq=" << sq << ", d=" << d;
        }
    }

    // For GQA, dK and dV should accumulate contributions from multiple Q heads
    // Verify that gradients are non-zero (as they should accumulate from 4 Q heads)
    float dkSum = 0.0f;
    for(int sq = 0; sq < 4; ++sq)
    {
        for(int d = 0; d < 8; ++d)
        {
            dkSum += std::abs(dK.getHostValue(0, 0, sq, d));
        }
    }
    EXPECT_GT(dkSum, 0.0f) << "dK should have non-zero gradients from GQA accumulation";
}

TEST(TestCpuFpReferenceSdpaBwdFp32, BackwardCausalMask)
{
    // Test backward pass with causal masking
    // [B=1, H=1, Sq=4, Skv=4, D=4, Dv=4]
    Tensor<float> q({1, 1, 4, 4});
    Tensor<float> k({1, 1, 4, 4});
    Tensor<float> v({1, 1, 4, 4});
    Tensor<float> o({1, 1, 4, 4});
    Tensor<float> dO({1, 1, 4, 4});
    Tensor<float> dQ({1, 1, 4, 4});
    Tensor<float> dK({1, 1, 4, 4});
    Tensor<float> dV({1, 1, 4, 4});

    q.fillWithRandomValues(-1.0f, 1.0f, 300);
    k.fillWithRandomValues(-1.0f, 1.0f, 301);
    v.fillWithRandomValues(-1.0f, 1.0f, 302);
    dO.fillWithRandomValues(-1.0f, 1.0f, 303);

    const bool causalMask = true;
    const hipdnn_data_sdk::utilities::TensorBase<float>* noMask = nullptr;

    // Forward pass with causal mask
    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, (causalMask) ? 0 : -1, true));

    // Backward pass with causal mask
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setMask(noMask).setBand(-1, (causalMask) ? 0 : -1, true));

    // Check gradients are finite
    for(int sq = 0; sq < 4; ++sq)
    {
        for(int d = 0; d < 4; ++d)
        {
            EXPECT_TRUE(std::isfinite(dQ.getHostValue(0, 0, sq, d)))
                << "dQ not finite at sq=" << sq << ", d=" << d;
            EXPECT_TRUE(std::isfinite(dK.getHostValue(0, 0, sq, d)))
                << "dK not finite at sq=" << sq << ", d=" << d;
            EXPECT_TRUE(std::isfinite(dV.getHostValue(0, 0, sq, d)))
                << "dV not finite at sq=" << sq << ", d=" << d;
        }
    }
}

// Compares LSE-based backward path against full softmax recomputation path.
// Both paths must use float tensors (matching ComputeDataType = float default)
// so that forward and backward compute at the same precision.
TEST(TestCpuFpReferenceSdpaBwd, BackwardWithLSE)
{
    // [B=1, H=2, Sq=4, Skv=4, D=8, Dv=8]
    Tensor<float> q({1, 2, 4, 8});
    Tensor<float> k({1, 2, 4, 8});
    Tensor<float> v({1, 2, 4, 8});
    Tensor<float> o({1, 2, 4, 8});
    Tensor<float> lse({1, 2, 4, 1});
    Tensor<float> dO({1, 2, 4, 8});
    Tensor<float> dQWithLse({1, 2, 4, 8});
    Tensor<float> dKWithLse({1, 2, 4, 8});
    Tensor<float> dVWithLse({1, 2, 4, 8});
    Tensor<float> dQNoLse({1, 2, 4, 8});
    Tensor<float> dKNoLse({1, 2, 4, 8});
    Tensor<float> dVNoLse({1, 2, 4, 8});

    q.fillWithRandomValues(-1.0f, 1.0f, 400);
    k.fillWithRandomValues(-1.0f, 1.0f, 401);
    v.fillWithRandomValues(-1.0f, 1.0f, 402);
    dO.fillWithRandomValues(-1.0f, 1.0f, 403);

    const TensorBase<float>* noMask = nullptr;

    // Forward pass with LSE
    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setLse(&lse));

    // Backward pass WITH LSE (efficient)
    CpuFpReferenceSdpa::backward(
        q, k, v, o, dO, dQWithLse, dKWithLse, dVWithLse, SdpaBwdOptions<float>{}.setLse(&lse));

    // Backward pass WITHOUT LSE (recompute from scratch)
    CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQNoLse, dKNoLse, dVNoLse);

    // Both paths compute in float, so results should be very close.
    // LSE path uses exp(score - lse) while no-LSE path uses exp(score - max) / sumExp.
    // These differ by FP operation ordering. If this tolerance causes flaky failures,
    // it can be relaxed to 1e-4f.
    const float tol = 1e-5f;
    for(int h = 0; h < 2; ++h)
    {
        for(int sq = 0; sq < 4; ++sq)
        {
            for(int d = 0; d < 8; ++d)
            {
                EXPECT_NEAR(
                    dQWithLse.getHostValue(0, h, sq, d), dQNoLse.getHostValue(0, h, sq, d), tol)
                    << "dQ mismatch at h=" << h << ", sq=" << sq << ", d=" << d;
                EXPECT_NEAR(
                    dKWithLse.getHostValue(0, h, sq, d), dKNoLse.getHostValue(0, h, sq, d), tol)
                    << "dK mismatch at h=" << h << ", sq=" << sq << ", d=" << d;
                EXPECT_NEAR(
                    dVWithLse.getHostValue(0, h, sq, d), dVNoLse.getHostValue(0, h, sq, d), tol)
                    << "dV mismatch at h=" << h << ", sq=" << sq << ", d=" << d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Finite-difference gradient checking
// ---------------------------------------------------------------------------
//
// Validates backward() by comparing its analytical gradients against numerical
// gradients computed via central finite differences on the forward pass:
//
//   dL/dX[i] ≈ (L(X + ε·e_i) − L(X − ε·e_i)) / (2ε)
//
// where L = Σ(dO ⊙ O) is a scalar loss and O = forward(Q, K, V).
// This is the gold-standard test for gradient correctness.

using hipdnn_test_sdk::detail::compareGradients;
using hipdnn_test_sdk::detail::computeDotProductLoss;
using hipdnn_test_sdk::detail::numericalGradient;

static void checkGradient(Tensor<float>& input,
                          const Tensor<float>& analyticalGrad,
                          const std::vector<int64_t>& shape,
                          const std::function<double()>& fwdLoss,
                          const std::string& label,
                          double eps = 1e-3,
                          double relTol = 1e-2,
                          double absTol = 1e-4)
{
    Tensor<float> numericalGrad(shape);
    numericalGradient(input, numericalGrad, eps, fwdLoss);
    const auto result = compareGradients(analyticalGrad, numericalGrad, relTol, absTol);
    EXPECT_EQ(result.failCount, 0) << label << " grad check failed: maxRelErr=" << result.maxRelErr
                                   << ", maxAbsErr=" << result.maxAbsErr;
}

TEST(TestCpuFpReferenceSdpaGradCheck, MHA)
{
    // MHA: H_q == H_kv, no masks
    // [B=1, H=2, Sq=3, Skv=3, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 2;
    constexpr int64_t SEQ_Q = 3;
    constexpr int64_t SEQ_KV = 3;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 1000);
    k.fillWithRandomValues(-0.5f, 0.5f, 1001);
    v.fillWithRandomValues(-0.5f, 0.5f, 1002);
    dO.fillWithRandomValues(-0.5f, 0.5f, 1003);

    // Analytical backward
    CpuFpReferenceSdpa::forward(q, k, v, o);

    Tensor<float> dQ({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV);

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(q, k, v, o);
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ");
    checkGradient(k, dK, {BATCH, HEADS, SEQ_KV, HEAD_DIM}, fwdLoss, "dK");
    checkGradient(v, dV, {BATCH, HEADS, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV");
}

TEST(TestCpuFpReferenceSdpaGradCheck, GQA)
{
    // GQA: H_q=4, H_kv=1 — tests KV gradient accumulation across Q heads
    // [B=1, H_q=4, H_kv=1, Sq=3, Skv=3, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS_Q = 4;
    constexpr int64_t HEADS_KV = 1;
    constexpr int64_t SEQ_Q = 3;
    constexpr int64_t SEQ_KV = 3;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 2000);
    k.fillWithRandomValues(-0.5f, 0.5f, 2001);
    v.fillWithRandomValues(-0.5f, 0.5f, 2002);
    dO.fillWithRandomValues(-0.5f, 0.5f, 2003);

    CpuFpReferenceSdpa::forward(q, k, v, o);

    Tensor<float> dQ({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV);

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(q, k, v, o);
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS_Q, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ");
    checkGradient(k, dK, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM}, fwdLoss, "dK");
    checkGradient(v, dV, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV");
}

TEST(TestCpuFpReferenceSdpaGradCheck, CausalMask)
{
    // MHA with causal masking
    // [B=1, H=1, Sq=4, Skv=4, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 1;
    constexpr int64_t SEQ_Q = 4;
    constexpr int64_t SEQ_KV = 4;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 3000);
    k.fillWithRandomValues(-0.5f, 0.5f, 3001);
    v.fillWithRandomValues(-0.5f, 0.5f, 3002);
    dO.fillWithRandomValues(-0.5f, 0.5f, 3003);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));

    Tensor<float> dQ({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q, k, v, o, dO, dQ, dK, dV, SdpaBwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (causal)");
    checkGradient(k, dK, {BATCH, HEADS, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (causal)");
    checkGradient(v, dV, {BATCH, HEADS, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (causal)");
}

TEST(TestCpuFpReferenceSdpaGradCheck, CustomScale)
{
    // MHA with a non-default attention scale
    // [B=1, H=1, Sq=3, Skv=3, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 1;
    constexpr int64_t SEQ_Q = 3;
    constexpr int64_t SEQ_KV = 3;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 4000);
    k.fillWithRandomValues(-0.5f, 0.5f, 4001);
    v.fillWithRandomValues(-0.5f, 0.5f, 4002);
    dO.fillWithRandomValues(-0.5f, 0.5f, 4003);

    const auto customScale = std::optional<float>{0.3f};
    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setScale(customScale));

    Tensor<float> dQ({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q, k, v, o, dO, dQ, dK, dV, SdpaBwdOptions<float>{}.setScale(customScale));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setScale(customScale));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (scale=0.3)");
    checkGradient(k, dK, {BATCH, HEADS, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (scale=0.3)");
    checkGradient(v, dV, {BATCH, HEADS, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (scale=0.3)");
}

TEST(TestCpuFpReferenceSdpaGradCheck, AdditiveMask)
{
    // MHA with an additive attention mask
    // [B=1, H=1, Sq=3, Skv=3, D=4, Dv=4], mask [Sq, Skv]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 1;
    constexpr int64_t SEQ_Q = 3;
    constexpr int64_t SEQ_KV = 3;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> mask({SEQ_Q, SEQ_KV});

    q.fillWithRandomValues(-0.5f, 0.5f, 5000);
    k.fillWithRandomValues(-0.5f, 0.5f, 5001);
    v.fillWithRandomValues(-0.5f, 0.5f, 5002);
    dO.fillWithRandomValues(-0.5f, 0.5f, 5003);

    // Partially suppress some positions
    mask.fillWithValue(0.0f);
    mask.setHostValue(-1e4f, 0, 2); // Block sq=0 attending to skv=2
    mask.setHostValue(-1e4f, 1, 0); // Block sq=1 attending to skv=0

    CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(&mask));

    Tensor<float> dQ({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q, k, v, o, dO, dQ, dK, dV, SdpaBwdOptions<float>{}.setMask(&mask));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(q, k, v, o, SdpaFwdOptions<float>{}.setMask(&mask));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (additive mask)");
    checkGradient(k, dK, {BATCH, HEADS, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (additive mask)");
    checkGradient(v, dV, {BATCH, HEADS, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (additive mask)");
}

// dBias against central finite differences of the forward w.r.t. the bias itself. Parameterized
// over the bias shape: full rank-4, and a [Sq, Skv] bias broadcast over batch and heads (the
// gradient is the sum over the broadcast dims). GQA with bottom-right causal and Sq < Skv keeps
// the band and the group reduction in play.
struct DBiasGradCase
{
    const char* name;
    std::vector<int64_t> maskDims;
};

class TestCpuFpReferenceSdpaGradCheckDBias : public ::testing::TestWithParam<DBiasGradCase>
{
};

TEST_P(TestCpuFpReferenceSdpaGradCheckDBias, MatchesFiniteDifferences)
{
    constexpr int64_t BATCH = 2;
    constexpr int64_t HEADS_Q = 4;
    constexpr int64_t HEADS_KV = 2;
    constexpr int64_t SEQ_Q = 3;
    constexpr int64_t SEQ_KV = 5;
    constexpr int64_t HEAD_DIM = 4;
    constexpr float SCALE = 0.6f;
    const auto& maskDims = GetParam().maskDims;

    Tensor<float> q({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> o({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dO({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> mask(maskDims);
    q.fillWithRandomValues(-0.5f, 0.5f, 9000);
    k.fillWithRandomValues(-0.5f, 0.5f, 9001);
    v.fillWithRandomValues(-0.5f, 0.5f, 9002);
    dO.fillWithRandomValues(-0.5f, 0.5f, 9003);
    mask.fillWithRandomValues(-0.5f, 0.5f, 9004);

    // Bottom-right causal: rightBound = 0, topLeftAlignment = false.
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setScale(SCALE).setMask(&mask).setBand(-1, 0, false));

    Tensor<float> dQ({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> dBias(maskDims);
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setScale(SCALE).setMask(&mask).setDBias(&dBias).setBand(
            -1, 0, false));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setScale(SCALE).setMask(&mask).setBand(-1, 0, false));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(mask, dBias, maskDims, fwdLoss, "dBias");
    // dQ must be unaffected by also requesting dBias.
    checkGradient(q, dQ, {BATCH, HEADS_Q, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (with dBias)");
}

INSTANTIATE_TEST_SUITE_P(,
                         TestCpuFpReferenceSdpaGradCheckDBias,
                         ::testing::Values(DBiasGradCase{"FullRank4", {2, 4, 3, 5}},
                                           DBiasGradCase{"PerHead", {1, 4, 3, 5}},
                                           DBiasGradCase{"BroadcastSqSkv", {3, 5}}),
                         [](const ::testing::TestParamInfo<DBiasGradCase>& info) {
                             return std::string(info.param.name);
                         });

// Positions removed by the band have no gradient, and a requested dBias must match the mask.
TEST(TestCpuFpReferenceSdpaBwd, DBiasZeroOnBandMaskedPositions)
{
    Tensor<float> q({1, 1, 3, 4});
    Tensor<float> k({1, 1, 3, 4});
    Tensor<float> v({1, 1, 3, 4});
    Tensor<float> o({1, 1, 3, 4});
    Tensor<float> dO({1, 1, 3, 4});
    Tensor<float> mask({3, 3});
    q.fillWithRandomValues(-1.0f, 1.0f, 9100);
    k.fillWithRandomValues(-1.0f, 1.0f, 9101);
    v.fillWithRandomValues(-1.0f, 1.0f, 9102);
    dO.fillWithRandomValues(-1.0f, 1.0f, 9103);
    mask.fillWithValue(0.0f);
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(&mask).setBand(-1, 0, true));

    Tensor<float> dQ({1, 1, 3, 4});
    Tensor<float> dK({1, 1, 3, 4});
    Tensor<float> dV({1, 1, 3, 4});
    Tensor<float> dBias({3, 3});
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setMask(&mask).setDBias(&dBias).setBand(-1, 0, true));
    for(int64_t i = 0; i < 3; ++i)
    {
        for(int64_t j = i + 1; j < 3; ++j)
        {
            EXPECT_EQ(dBias.getHostValue(i, j), 0.0f) << "i=" << i << " j=" << j;
        }
    }

    Tensor<float> wrongShape({1, 3, 3});
    EXPECT_THROW(
        CpuFpReferenceSdpa::backward(
            q,
            k,
            v,
            o,
            dO,
            dQ,
            dK,
            dV,
            SdpaBwdOptions<float>{}.setMask(&mask).setDBias(&wrongShape).setBand(-1, 0, true)),
        std::invalid_argument);
    const TensorBase<float>* noMask = nullptr;
    EXPECT_THROW(CpuFpReferenceSdpa::backward(
                     q,
                     k,
                     v,
                     o,
                     dO,
                     dQ,
                     dK,
                     dV,
                     SdpaBwdOptions<float>{}.setMask(noMask).setDBias(&dBias).setBand(-1, 0, true)),
                 std::invalid_argument);
}

// Keys no row sees (outside every row's window, past seq_len_kv) never reach a gradient: NaN and
// infinity in K and V there give dQ, dK, dV and dBias bit-identical to zeros there, and dK and
// dV at those keys are exactly 0. O and dO stay finite, so the check isolates the backward.
TEST(TestCpuFpReferenceSdpaBwd, KeysNoRowSeesDoNotLeak)
{
    constexpr int64_t B = 2;
    constexpr int64_t H = 2;
    constexpr int64_t SQ = 3;
    constexpr int64_t SKV = 10;
    constexpr int64_t D = 4;
    struct Case
    {
        const char* name;
        int64_t left;
        int64_t right;
        bool topLeft;
        bool withSeqLens;
        // Whether key j of batch b is seen by no row.
        std::function<bool(int64_t, int64_t)> removed;
    };
    const std::vector<Case> cases{
        {"CausalTopLeftPastTheQueries",
         -1,
         0,
         true,
         false,
         [](int64_t, int64_t j) { return j >= SQ; }},
        // Row i sees keys [i + 6, i + 7]: keys 0..5 are in no window.
        {"BottomRightWindowBelowEveryRow",
         2,
         0,
         false,
         false,
         [](int64_t, int64_t j) { return j < 6; }},
        {"SeqLenKvTail",
         -1,
         -1,
         false,
         true,
         [](int64_t b, int64_t j) { return b == 1 && j >= 7; }},
    };
    const std::array<float, 3> poisons{std::numeric_limits<float>::quiet_NaN(),
                                       std::numeric_limits<float>::infinity(),
                                       -std::numeric_limits<float>::infinity()};
    const auto sameBits = [](float x, float y) {
        uint32_t xBits = 0;
        uint32_t yBits = 0;
        std::memcpy(&xBits, &x, sizeof(float));
        std::memcpy(&yBits, &y, sizeof(float));
        return xBits == yBits;
    };
    const auto bitsEqual = [&](const Tensor<float>& x, const Tensor<float>& y) {
        bool equal = true;
        for(int64_t b = 0; b < x.dims()[0]; ++b)
        {
            for(int64_t h = 0; h < x.dims()[1]; ++h)
            {
                for(int64_t s = 0; s < x.dims()[2]; ++s)
                {
                    for(int64_t d = 0; d < x.dims()[3]; ++d)
                    {
                        equal = equal
                                && sameBits(x.getHostValue(b, h, s, d), y.getHostValue(b, h, s, d));
                    }
                }
            }
        }
        return equal;
    };
    const auto fillRemoved = [&](Tensor<float>& t, const Case& c, float value) {
        for(int64_t b = 0; b < B; ++b)
        {
            for(int64_t h = 0; h < H; ++h)
            {
                for(int64_t j = 0; j < SKV; ++j)
                {
                    if(!c.removed(b, j))
                    {
                        continue;
                    }
                    for(int64_t d = 0; d < D; ++d)
                    {
                        t.setHostValue(value, b, h, j, d);
                    }
                }
            }
        }
    };

    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.name);
        Tensor<float> q({B, H, SQ, D});
        Tensor<float> o({B, H, SQ, D});
        Tensor<float> dO({B, H, SQ, D});
        Tensor<float> mask({SQ, SKV});
        Tensor<int32_t> seqLenQ({B, 1, 1, 1});
        Tensor<int32_t> seqLenKv({B, 1, 1, 1});
        q.fillWithRandomValues(-1.0F, 1.0F, 9200);
        dO.fillWithRandomValues(-1.0F, 1.0F, 9203);
        mask.fillWithRandomValues(-0.5F, 0.5F, 9204);
        seqLenQ.fillWithValue(static_cast<int32_t>(SQ));
        seqLenKv.setHostValue(static_cast<int32_t>(SKV), 0, 0, 0, 0);
        seqLenKv.setHostValue(7, 1, 0, 0, 0);

        // K or V with @p removedValue at every removed key and the same live values otherwise.
        const auto makeKv = [&](unsigned int seed, float removedValue) {
            Tensor<float> t({B, H, SKV, D});
            t.fillWithRandomValues(-1.0F, 1.0F, seed);
            fillRemoved(t, c, removedValue);
            return t;
        };
        const auto k = makeKv(9201, 0.0F);
        const auto v = makeKv(9202, 0.0F);

        auto fwdOptions
            = SdpaFwdOptions<float>{}.setMask(&mask).setBand(c.left, c.right, c.topLeft);
        if(c.withSeqLens)
        {
            fwdOptions.setSeqLens(&seqLenQ, &seqLenKv);
        }
        CpuFpReferenceSdpa::forward(q, k, v, o, fwdOptions);

        const auto run = [&](const Tensor<float>& kIn,
                             const Tensor<float>& vIn,
                             Tensor<float>& dQ,
                             Tensor<float>& dK,
                             Tensor<float>& dV,
                             Tensor<float>& dBias) {
            auto opts = SdpaBwdOptions<float>{}.setMask(&mask).setDBias(&dBias).setBand(
                c.left, c.right, c.topLeft);
            if(c.withSeqLens)
            {
                opts.setSeqLens(&seqLenQ, &seqLenKv);
            }
            CpuFpReferenceSdpa::backward(q, kIn, vIn, o, dO, dQ, dK, dV, opts);
        };

        Tensor<float> cleanDq({B, H, SQ, D});
        Tensor<float> cleanDk({B, H, SKV, D});
        Tensor<float> cleanDv({B, H, SKV, D});
        Tensor<float> cleanDbias({SQ, SKV});
        run(k, v, cleanDq, cleanDk, cleanDv, cleanDbias);

        for(const float poison : poisons)
        {
            SCOPED_TRACE("poison = " + std::to_string(poison));
            const auto kBad = makeKv(9201, poison);
            const auto vBad = makeKv(9202, poison);
            Tensor<float> dQ({B, H, SQ, D});
            Tensor<float> dK({B, H, SKV, D});
            Tensor<float> dV({B, H, SKV, D});
            Tensor<float> dBias({SQ, SKV});
            run(kBad, vBad, dQ, dK, dV, dBias);
            EXPECT_TRUE(bitsEqual(dQ, cleanDq));
            EXPECT_TRUE(bitsEqual(dK, cleanDk));
            EXPECT_TRUE(bitsEqual(dV, cleanDv));
            for(int64_t i = 0; i < SQ; ++i)
            {
                for(int64_t j = 0; j < SKV; ++j)
                {
                    EXPECT_TRUE(sameBits(dBias.getHostValue(i, j), cleanDbias.getHostValue(i, j)))
                        << "dBias(" << i << ", " << j << ")";
                }
            }
            for(int64_t b = 0; b < B; ++b)
            {
                for(int64_t h = 0; h < H; ++h)
                {
                    for(int64_t j = 0; j < SKV; ++j)
                    {
                        if(!c.removed(b, j))
                        {
                            continue;
                        }
                        for(int64_t d = 0; d < D; ++d)
                        {
                            EXPECT_EQ(dK.getHostValue(b, h, j, d), 0.0F);
                            EXPECT_EQ(dV.getHostValue(b, h, j, d), 0.0F);
                        }
                    }
                }
            }
        }
    }
}

// Dropout with an explicit mask (cuDNN custom dropout): O = (P * scale * mask) V. With
// dropoutScaleInv = 1 / scale the backward is the exact gradient, including dBias.
TEST(TestCpuFpReferenceSdpaGradCheck, ExplicitMaskDropout)
{
    constexpr int64_t BATCH = 2;
    constexpr int64_t HEADS_Q = 4;
    constexpr int64_t HEADS_KV = 2;
    constexpr int64_t SEQ_Q = 3;
    constexpr int64_t SEQ_KV = 5;
    constexpr int64_t HEAD_DIM = 4;
    constexpr float SCALE = 0.7f;
    constexpr float KEEP = 0.6f;
    const float dropoutScale = 1.0f / KEEP;

    Tensor<float> q({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> o({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dO({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> bias({SEQ_Q, SEQ_KV});
    Tensor<float> keepMask({1, HEADS_Q, SEQ_Q, SEQ_KV}); // broadcast over batch
    q.fillWithRandomValues(-0.5f, 0.5f, 9500);
    k.fillWithRandomValues(-0.5f, 0.5f, 9501);
    v.fillWithRandomValues(-0.5f, 0.5f, 9502);
    dO.fillWithRandomValues(-0.5f, 0.5f, 9503);
    bias.fillWithRandomValues(-0.5f, 0.5f, 9504);
    Tensor<float> uniform({1, HEADS_Q, SEQ_Q, SEQ_KV});
    uniform.fillWithRandomValues(0.0f, 1.0f, 9505);
    for(size_t i = 0; i < keepMask.elementCount(); ++i)
    {
        keepMask.memory().hostData()[i] = uniform.memory().hostData()[i] < KEEP ? 1.0f : 0.0f;
    }

    const auto fwd = [&]() {
        CpuFpReferenceSdpa::forward(q,
                                    k,
                                    v,
                                    o,
                                    SdpaFwdOptions<float>{}
                                        .setScale(SCALE)
                                        .setMask(&bias)
                                        .setBand(-1, 0, false)
                                        .setDropout(&keepMask, dropoutScale));
    };
    fwd();

    Tensor<float> dQ({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> dBias({SEQ_Q, SEQ_KV});
    CpuFpReferenceSdpa::backward(q,
                                 k,
                                 v,
                                 o,
                                 dO,
                                 dQ,
                                 dK,
                                 dV,
                                 SdpaBwdOptions<float>{}
                                     .setScale(SCALE)
                                     .setMask(&bias)
                                     .setDBias(&dBias)
                                     .setBand(-1, 0, false)
                                     .setDropout(&keepMask, dropoutScale, KEEP));

    const auto fwdLoss = [&]() -> double {
        fwd();
        return computeDotProductLoss(dO, o);
    };
    checkGradient(q, dQ, {BATCH, HEADS_Q, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (dropout)");
    checkGradient(k, dK, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (dropout)");
    checkGradient(v, dV, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM}, fwdLoss, "dV (dropout)");
    checkGradient(bias, dBias, {SEQ_Q, SEQ_KV}, fwdLoss, "dBias (dropout)");
}

namespace
{
struct SinkGradCase
{
    int64_t headsKv;
    int64_t leftBound;
    int64_t rightBound;
    bool topLeft;
    // Keep probability of an explicit random keep mask (scale 1 / keep, scale_inv keep), if any.
    std::optional<float> keep;
};

// Compares the backward's dQ, dK, dV and dSink with central finite differences of the
// forward-with-sink loss sum(dO * O). With dropout it also pins that dSink uses the raw
// D = rowsum(dO * O): D scaled by the dropout scale_inv gives a different, wrong dSink.
void expectSinkGradientsMatchFiniteDifferences(const SinkGradCase& c)
{
    constexpr int64_t BATCH = 2;
    constexpr int64_t HEADS_Q = 4;
    constexpr int64_t SEQ_Q = 5;
    constexpr int64_t SEQ_KV = 5;
    constexpr int64_t HEAD_DIM = 4;
    constexpr float SCALE = 0.7F;
    const auto headsKv = c.headsKv;

    Tensor<float> q({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, headsKv, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, headsKv, SEQ_KV, HEAD_DIM});
    Tensor<float> o({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dO({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> lse({BATCH, HEADS_Q, SEQ_Q, 1});
    Tensor<float> sink({1, HEADS_Q, 1, 1});
    Tensor<float> keepMask({1, HEADS_Q, SEQ_Q, SEQ_KV});
    q.fillWithRandomValues(-0.5F, 0.5F, 9800);
    k.fillWithRandomValues(-0.5F, 0.5F, 9801);
    v.fillWithRandomValues(-0.5F, 0.5F, 9802);
    sink.fillWithRandomValues(0.2F, 1.2F, 9803);
    if(c.keep.has_value())
    {
        Tensor<float> uniform({1, HEADS_Q, SEQ_Q, SEQ_KV});
        uniform.fillWithRandomValues(0.0F, 1.0F, 9804);
        for(size_t i = 0; i < keepMask.elementCount(); ++i)
        {
            keepMask.memory().hostData()[i]
                = uniform.memory().hostData()[i] < c.keep.value() ? 1.0F : 0.0F;
        }
    }
    const auto dropoutScale
        = c.keep.has_value() ? std::optional<float>(1.0F / c.keep.value()) : std::nullopt;
    const auto dropoutScaleInv = c.keep;
    Tensor<float>* keepMaskPtr = c.keep.has_value() ? &keepMask : nullptr;

    const auto fwd = [&]() {
        CpuFpReferenceSdpa::forward(q,
                                    k,
                                    v,
                                    o,
                                    SdpaFwdOptions<float>{}
                                        .setScale(SCALE)
                                        .setBand(c.leftBound, c.rightBound, c.topLeft)
                                        .setSink(&sink)
                                        .setDropout(keepMaskPtr, dropoutScale)
                                        .setLse(&lse));
    };
    fwd();
    // dO = 2 * O (fixed from here on) so D = dO . O, and with it dSink, is clearly nonzero.
    for(int64_t b = 0; b < BATCH; ++b)
    {
        for(int64_t h = 0; h < HEADS_Q; ++h)
        {
            for(int64_t sq = 0; sq < SEQ_Q; ++sq)
            {
                for(int64_t d = 0; d < HEAD_DIM; ++d)
                {
                    dO.setHostValue(2.0F * o.getHostValue(b, h, sq, d), b, h, sq, d);
                }
            }
        }
    }

    Tensor<float> dQ({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, headsKv, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, headsKv, SEQ_KV, HEAD_DIM});
    Tensor<float> dSink({1, HEADS_Q, 1, 1});
    CpuFpReferenceSdpa::backward(q,
                                 k,
                                 v,
                                 o,
                                 dO,
                                 dQ,
                                 dK,
                                 dV,
                                 SdpaBwdOptions<float>{}
                                     .setScale(SCALE)
                                     .setLse(&lse)
                                     .setBand(c.leftBound, c.rightBound, c.topLeft)
                                     .setDropout(keepMaskPtr, dropoutScale, dropoutScaleInv)
                                     .setSink(&sink, &dSink));

    const auto fwdLoss = [&]() -> double {
        fwd();
        return computeDotProductLoss(dO, o);
    };
    checkGradient(sink, dSink, {1, HEADS_Q, 1, 1}, fwdLoss, "dSink");
    checkGradient(q, dQ, {BATCH, HEADS_Q, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (sink)");
    checkGradient(k, dK, {BATCH, headsKv, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (sink)");
    checkGradient(v, dV, {BATCH, headsKv, SEQ_KV, HEAD_DIM}, fwdLoss, "dV (sink)");

    if(c.keep.has_value())
    {
        // fwdLoss reran the forward on perturbed inputs; restore o and lse before reading them.
        fwd();
        for(int64_t h = 0; h < HEADS_Q; ++h)
        {
            double raw = 0.0;
            for(int64_t b = 0; b < BATCH; ++b)
            {
                for(int64_t sq = 0; sq < SEQ_Q; ++sq)
                {
                    double dRow = 0.0;
                    for(int64_t d = 0; d < HEAD_DIM; ++d)
                    {
                        dRow += static_cast<double>(dO.getHostValue(b, h, sq, d))
                                * static_cast<double>(o.getHostValue(b, h, sq, d));
                    }
                    raw -= std::exp(static_cast<double>(sink.getHostValue(0, h, 0, 0))
                                    - static_cast<double>(lse.getHostValue(b, h, sq, 0)))
                           * dRow;
                }
            }
            const auto actual = static_cast<double>(dSink.getHostValue(0, h, 0, 0));
            EXPECT_NEAR(actual, raw, 1e-5) << "head " << h;
            // Scaling D by scale_inv would move dSink by (1 - keep) * raw.
            EXPECT_GT(std::abs(actual - raw * static_cast<double>(c.keep.value())), 1e-3)
                << "head " << h;
        }
    }
}
} // namespace

TEST(TestCpuFpReferenceSdpaGradCheck, SinkDSink)
{
    expectSinkGradientsMatchFiniteDifferences({4, -1, -1, true, std::nullopt});
}

// The sink is never dropped: with an explicit keep mask dSink still equals the gradient of the
// forward loss, and it is built from the raw D.
TEST(TestCpuFpReferenceSdpaGradCheck, SinkDSinkWithExplicitMaskDropout)
{
    expectSinkGradientsMatchFiniteDifferences({2, -1, 0, false, 0.6F});
}

// GQA (4 query heads on 2 KV heads) with a diagonal band: dSink is indexed by query head.
TEST(TestCpuFpReferenceSdpaGradCheck, SinkWithBandAndGqa)
{
    expectSinkGradientsMatchFiniteDifferences({2, 2, 1, true, std::nullopt});
}

// Dropout does not renormalize: O = scale * sum_j P_j * mask_j * V_j, and the LSE is the
// pre-dropout softmax's.
TEST(TestCpuFpReferenceSdpaFp64, ExplicitMaskDropoutForwardClosedForm)
{
    Tensor<double> q({1, 1, 1, 2});
    Tensor<double> k({1, 1, 3, 2});
    Tensor<double> v({1, 1, 3, 1});
    Tensor<double> o({1, 1, 1, 1});
    Tensor<float> lse({1, 1, 1, 1});
    q.fillWithValue(0.0); // uniform softmax: P_j = 1/3
    k.fillWithValue(1.0);
    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(10.0, 0, 0, 1, 0);
    v.setHostValue(100.0, 0, 0, 2, 0);
    Tensor<float> keepMask({1, 1, 1, 3});
    keepMask.setHostValue(1.0f, 0, 0, 0, 0);
    keepMask.setHostValue(0.0f, 0, 0, 0, 1);
    keepMask.setHostValue(1.0f, 0, 0, 0, 2);
    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setDropout(&keepMask, 2.0f).setLse(&lse));
    // Compute type is fp32, so the result is exact to about 1e-7 relative.
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 2.0 * (1.0 + 100.0) / 3.0, 1e-4);
    EXPECT_NEAR(lse.getHostValue(0, 0, 0, 0), std::log(3.0), 1e-6);
}

// Softcap closed form: one query, two keys with scores 3 and 0 (q = [3, 0], k0 = [1, 0],
// k1 = [0, 0]); with c = 1 the capped scores are tanh(3) and 0, and LSE = ln(e^tanh(3) + 1).
// A very large cap is (to fp32 precision) no cap.
TEST(TestCpuFpReferenceSdpaFp64, SoftcapClosedFormAndLargeCapLimit)
{
    Tensor<double> q({1, 1, 1, 2});
    Tensor<double> k({1, 1, 2, 2});
    Tensor<double> v({1, 1, 2, 1});
    Tensor<double> o({1, 1, 1, 1});
    Tensor<float> lse({1, 1, 1, 1});
    q.fillWithValue(0.0);
    k.fillWithValue(0.0);
    q.setHostValue(3.0, 0, 0, 0, 0);
    k.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(1.0, 0, 0, 0, 0);
    v.setHostValue(0.0, 0, 0, 1, 0);
    const TensorBase<float>* noMask = nullptr;
    const auto run = [&](std::optional<float> cap) {
        CpuFpReferenceSdpa::forward(
            q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setSoftcap(cap).setLse(&lse));
    };
    run(1.0f);
    const double capped = std::tanh(3.0);
    EXPECT_NEAR(lse.getHostValue(0, 0, 0, 0), std::log(std::exp(capped) + 1.0), 1e-5);
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), std::exp(capped) / (std::exp(capped) + 1.0), 1e-5);

    run(1.0e6f);
    const double oLarge = o.getHostValue(0, 0, 0, 0);
    run(std::nullopt);
    EXPECT_NEAR(oLarge, o.getHostValue(0, 0, 0, 0), 1e-5);

    EXPECT_THROW(run(0.0f), std::invalid_argument);
    EXPECT_THROW(run(-1.0f), std::invalid_argument);
}

// cuDNN's ALiBi slopes (cudnn-frontend fp16_ref.py): for 8 heads 2^-1 .. 2^-8; for 6 heads the 4
// power-of-two slopes 2^-2, 2^-4, 2^-6, 2^-8 followed by 2^-1, 2^-3.
TEST(TestCpuFpReferenceSdpaFp64, AlibiSlopesMatchCudnn)
{
    for(int64_t h = 0; h < 8; ++h)
    {
        EXPECT_DOUBLE_EQ(CpuFpReferenceSdpa::alibiSlope(h, 8),
                         std::pow(2.0, -(static_cast<double>(h) + 1.0)));
    }
    const std::vector<double> six = {0.25, 0.0625, 0.015625, 0.00390625, 0.5, 0.125};
    for(int64_t h = 0; h < 6; ++h)
    {
        EXPECT_DOUBLE_EQ(CpuFpReferenceSdpa::alibiSlope(h, 6), six[static_cast<size_t>(h)]);
    }
}

// ALiBi closed form: Q = K = 0, so each score is the ALiBi term (skv - sq) * m. With top-left
// causal masking and one head (slope m = 2^-8), row 2 weights keys 0, 1, 2 by exp(-2m), exp(-m), 1.
// V is the key index, so O is the weighted mean index. The pipeline computes in float, hence 1e-6.
TEST(TestCpuFpReferenceSdpaFp64, AlibiClosedForm)
{
    Tensor<double> q({1, 1, 3, 2});
    Tensor<double> k({1, 1, 3, 2});
    Tensor<double> v({1, 1, 3, 1});
    Tensor<double> o({1, 1, 3, 1});
    q.fillWithValue(0.0);
    k.fillWithValue(0.0);
    for(int64_t j = 0; j < 3; ++j)
    {
        v.setHostValue(static_cast<double>(j), 0, 0, j, 0);
    }
    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true).setAlibi(true));
    const double m = CpuFpReferenceSdpa::alibiSlope(0, 1);
    EXPECT_DOUBLE_EQ(m, std::pow(2.0, -8.0));
    const double w0 = std::exp(-2.0 * m);
    const double w1 = std::exp(-m);
    EXPECT_NEAR(o.getHostValue(0, 0, 2, 0), (w1 + 2.0) / (w0 + w1 + 1.0), 1e-6);
    EXPECT_NEAR(o.getHostValue(0, 0, 1, 0), 1.0 / (std::exp(-m) + 1.0), 1e-6);
    EXPECT_NEAR(o.getHostValue(0, 0, 0, 0), 0.0, 1e-6);
}

// Score modifiers, checked against finite differences with GQA, a bias + dBias and a causal band.
// Logit softcap (reference-only extension, SEM-020): scores become c * tanh(s / c) after the scale
// and before bias and masks, and the backward is the exact gradient, including dBias; the small
// cap puts tanh well into its nonlinear range. ALiBi has no parameters: the backward is the
// ordinary one through the shifted probabilities.
struct ScoreModGradCase
{
    const char* name;
    int64_t seqQ;
    int64_t seqKv;
    float scale;
    std::optional<float> softcap;
    bool alibi;
    bool topLeft;
    unsigned int seed;
};

class TestCpuFpReferenceSdpaScoreModGradCheck : public ::testing::TestWithParam<ScoreModGradCase>
{
};

TEST_P(TestCpuFpReferenceSdpaScoreModGradCheck, MatchesFiniteDifferences)
{
    const auto& c = GetParam();
    constexpr int64_t BATCH = 2;
    constexpr int64_t HEADS_Q = 4;
    constexpr int64_t HEADS_KV = 2;
    constexpr int64_t HEAD_DIM = 4;

    Tensor<float> q({BATCH, HEADS_Q, c.seqQ, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS_KV, c.seqKv, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS_KV, c.seqKv, HEAD_DIM});
    Tensor<float> o({BATCH, HEADS_Q, c.seqQ, HEAD_DIM});
    Tensor<float> dO({BATCH, HEADS_Q, c.seqQ, HEAD_DIM});
    Tensor<float> bias({c.seqQ, c.seqKv});
    q.fillWithRandomValues(-0.8f, 0.8f, c.seed);
    k.fillWithRandomValues(-0.8f, 0.8f, c.seed + 1);
    v.fillWithRandomValues(-0.5f, 0.5f, c.seed + 2);
    dO.fillWithRandomValues(-0.5f, 0.5f, c.seed + 3);
    bias.fillWithRandomValues(-0.5f, 0.5f, c.seed + 4);

    const auto fwd = [&]() {
        CpuFpReferenceSdpa::forward(q,
                                    k,
                                    v,
                                    o,
                                    SdpaFwdOptions<float>{}
                                        .setScale(c.scale)
                                        .setMask(&bias)
                                        .setBand(-1, 0, c.topLeft)
                                        .setSoftcap(c.softcap)
                                        .setAlibi(c.alibi));
    };
    fwd();

    Tensor<float> dQ({BATCH, HEADS_Q, c.seqQ, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS_KV, c.seqKv, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS_KV, c.seqKv, HEAD_DIM});
    Tensor<float> dBias({c.seqQ, c.seqKv});
    CpuFpReferenceSdpa::backward(q,
                                 k,
                                 v,
                                 o,
                                 dO,
                                 dQ,
                                 dK,
                                 dV,
                                 SdpaBwdOptions<float>{}
                                     .setScale(c.scale)
                                     .setMask(&bias)
                                     .setDBias(&dBias)
                                     .setBand(-1, 0, c.topLeft)
                                     .setSoftcap(c.softcap)
                                     .setAlibi(c.alibi));

    const auto fwdLoss = [&]() -> double {
        fwd();
        return computeDotProductLoss(dO, o);
    };
    checkGradient(q, dQ, {BATCH, HEADS_Q, c.seqQ, HEAD_DIM}, fwdLoss, "dQ");
    checkGradient(k, dK, {BATCH, HEADS_KV, c.seqKv, HEAD_DIM}, fwdLoss, "dK");
    checkGradient(v, dV, {BATCH, HEADS_KV, c.seqKv, HEAD_DIM}, fwdLoss, "dV");
    checkGradient(bias, dBias, {c.seqQ, c.seqKv}, fwdLoss, "dBias");
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestCpuFpReferenceSdpaScoreModGradCheck,
    ::testing::Values(ScoreModGradCase{"SoftcapBottomRight", 3, 5, 1.5f, 0.8f, false, false, 9600},
                      ScoreModGradCase{"AlibiTopLeft", 5, 5, 1.2f, std::nullopt, true, true, 9700}),
    [](const ::testing::TestParamInfo<ScoreModGradCase>& info) {
        return std::string(info.param.name);
    });

TEST(TestCpuFpReferenceSdpaGradCheck, GQACausalMask)
{
    // Combined: GQA + causal mask
    // [B=1, H_q=4, H_kv=2, Sq=4, Skv=4, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS_Q = 4;
    constexpr int64_t HEADS_KV = 2;
    constexpr int64_t SEQ_Q = 4;
    constexpr int64_t SEQ_KV = 4;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 6000);
    k.fillWithRandomValues(-0.5f, 0.5f, 6001);
    v.fillWithRandomValues(-0.5f, 0.5f, 6002);
    dO.fillWithRandomValues(-0.5f, 0.5f, 6003);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward(
        q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));

    Tensor<float> dQ({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q, k, v, o, dO, dQ, dK, dV, SdpaBwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q, k, v, o, SdpaFwdOptions<float>{}.setMask(noMask).setBand(-1, 0, true));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS_Q, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (GQA+causal)");
    checkGradient(k, dK, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (GQA+causal)");
    checkGradient(v, dV, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (GQA+causal)");
}

TEST(TestCpuFpReferenceSdpaBwdBf16, BackwardBasic)
{
    // Test backward pass with BFloat16 data type
    // [B=1, H=1, Sq=4, Skv=4, D=8, Dv=8]
    Tensor<bfloat16> q({1, 1, 4, 8});
    Tensor<bfloat16> k({1, 1, 4, 8});
    Tensor<bfloat16> v({1, 1, 4, 8});
    Tensor<bfloat16> o({1, 1, 4, 8});
    Tensor<bfloat16> dO({1, 1, 4, 8});
    Tensor<bfloat16> dQ({1, 1, 4, 8});
    Tensor<bfloat16> dK({1, 1, 4, 8});
    Tensor<bfloat16> dV({1, 1, 4, 8});

    q.fillWithRandomValues(bfloat16(-1.0f), bfloat16(1.0f), 500);
    k.fillWithRandomValues(bfloat16(-1.0f), bfloat16(1.0f), 501);
    v.fillWithRandomValues(bfloat16(-1.0f), bfloat16(1.0f), 502);
    dO.fillWithRandomValues(bfloat16(-1.0f), bfloat16(1.0f), 503);

    // Forward pass
    CpuFpReferenceSdpa::forward(q, k, v, o);

    // Backward pass
    CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV);

    // Check gradients are finite (BFloat16 has limited precision)
    for(int sq = 0; sq < 4; ++sq)
    {
        for(int d = 0; d < 8; ++d)
        {
            const float dqVal = static_cast<float>(dQ.getHostValue(0, 0, sq, d));
            EXPECT_TRUE(std::isfinite(dqVal)) << "dQ not finite at sq=" << sq << ", d=" << d;
            const float dkVal = static_cast<float>(dK.getHostValue(0, 0, sq, d));
            EXPECT_TRUE(std::isfinite(dkVal)) << "dK not finite at sq=" << sq << ", d=" << d;
            const float dvVal = static_cast<float>(dV.getHostValue(0, 0, sq, d));
            EXPECT_TRUE(std::isfinite(dvVal)) << "dV not finite at sq=" << sq << ", d=" << d;
        }
    }
}

TEST(TestCpuFpReferenceSdpaBwdFp32, BackwardGqaDifferentKVHeads)
{
    // Test backward with independent K and V head counts: H_q=4, H_k=2, H_v=1
    // Mirrors the forward GqaDifferentKVHeads test.
    // [B=1, H_q=4, H_k=2, H_v=1, Sq=3, Skv=3, D=4, Dv=4]
    Tensor<float> q({1, 4, 3, 4});
    Tensor<float> k({1, 2, 3, 4});
    Tensor<float> v({1, 1, 3, 4});
    Tensor<float> o({1, 4, 3, 4});
    Tensor<float> dO({1, 4, 3, 4});
    Tensor<float> dQ({1, 4, 3, 4});
    Tensor<float> dK({1, 2, 3, 4});
    Tensor<float> dV({1, 1, 3, 4});

    q.fillWithRandomValues(-1.0f, 1.0f, 600);
    k.fillWithRandomValues(-1.0f, 1.0f, 601);
    v.fillWithRandomValues(-1.0f, 1.0f, 602);
    dO.fillWithRandomValues(-1.0f, 1.0f, 603);

    // Forward pass
    CpuFpReferenceSdpa::forward(q, k, v, o);

    // Backward pass with different K and V head counts
    CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV);

    // Check dQ gradients are finite (4 Q heads)
    for(int h = 0; h < 4; ++h)
    {
        for(int sq = 0; sq < 3; ++sq)
        {
            for(int d = 0; d < 4; ++d)
            {
                EXPECT_TRUE(std::isfinite(dQ.getHostValue(0, h, sq, d)))
                    << "dQ not finite at h=" << h << ", sq=" << sq << ", d=" << d;
            }
        }
    }

    // Check dK gradients are finite (2 K heads)
    for(int h = 0; h < 2; ++h)
    {
        for(int sq = 0; sq < 3; ++sq)
        {
            for(int d = 0; d < 4; ++d)
            {
                EXPECT_TRUE(std::isfinite(dK.getHostValue(0, h, sq, d)))
                    << "dK not finite at h=" << h << ", sq=" << sq << ", d=" << d;
            }
        }
    }

    // Check dV gradients are finite (1 V head)
    for(int sq = 0; sq < 3; ++sq)
    {
        for(int d = 0; d < 4; ++d)
        {
            EXPECT_TRUE(std::isfinite(dV.getHostValue(0, 0, sq, d)))
                << "dV not finite at sq=" << sq << ", d=" << d;
        }
    }

    // dK should accumulate from 2 Q heads per K head
    float dkSum = 0.0f;
    for(int h = 0; h < 2; ++h)
    {
        for(int sq = 0; sq < 3; ++sq)
        {
            for(int d = 0; d < 4; ++d)
            {
                dkSum += std::abs(dK.getHostValue(0, h, sq, d));
            }
        }
    }
    EXPECT_GT(dkSum, 0.0f) << "dK should have non-zero gradients from GQA accumulation";

    // dV should accumulate from all 4 Q heads into the single V head
    float dvSum = 0.0f;
    for(int sq = 0; sq < 3; ++sq)
    {
        for(int d = 0; d < 4; ++d)
        {
            dvSum += std::abs(dV.getHostValue(0, 0, sq, d));
        }
    }
    EXPECT_GT(dvSum, 0.0f) << "dV should have non-zero gradients from GQA accumulation";
}

// ---------------------------------------------------------------------------
// Backward validation tests (error cases)
// ---------------------------------------------------------------------------

TEST(TestCpuFpReferenceSdpaBwd, BackwardWrongRankQ)
{
    const Tensor<float> q({1, 2, 4}); // rank-3 instead of rank-4
    const Tensor<float> k({1, 1, 4, 8});
    const Tensor<float> v({1, 1, 4, 8});
    const Tensor<float> o({1, 1, 4, 8});
    const Tensor<float> dO({1, 1, 4, 8});
    Tensor<float> dQ({1, 2, 4});
    Tensor<float> dK({1, 1, 4, 8});
    Tensor<float> dV({1, 1, 4, 8});

    EXPECT_THROW(CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV), std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaBwd, BackwardWrongRankDK)
{
    const Tensor<float> q({1, 1, 4, 8});
    const Tensor<float> k({1, 1, 4, 8});
    const Tensor<float> v({1, 1, 4, 8});
    const Tensor<float> o({1, 1, 4, 8});
    const Tensor<float> dO({1, 1, 4, 8});
    Tensor<float> dQ({1, 1, 4, 8});
    Tensor<float> dK({1, 4, 8}); // rank-3 instead of rank-4
    Tensor<float> dV({1, 1, 4, 8});

    EXPECT_THROW(CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV), std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaBwd, BackwardAttnMaskWrongShapeThrows)
{
    const Tensor<float> q({1, 2, 3, 4});
    const Tensor<float> k({1, 2, 5, 4});
    const Tensor<float> v({1, 2, 5, 4});
    const Tensor<float> o({1, 2, 3, 4});
    const Tensor<float> dO({1, 2, 3, 4});
    Tensor<float> dQ({1, 2, 3, 4});
    Tensor<float> dK({1, 2, 5, 4});
    Tensor<float> dV({1, 2, 5, 4});

    // [Sq, Skv + 1] does not right-align to [B, H, Sq, Skv] = [1, 2, 3, 5]; a dBias of the same
    // shape passes its own check and still does not make the mask valid.
    const Tensor<float> wrongKv({3, 6});
    Tensor<float> dBias({3, 6});
    EXPECT_THROW(CpuFpReferenceSdpa::backward(
                     q, k, v, o, dO, dQ, dK, dV, SdpaBwdOptions<float>{}.setMask(&wrongKv)),
                 std::invalid_argument);
    EXPECT_THROW(
        CpuFpReferenceSdpa::backward(
            q, k, v, o, dO, dQ, dK, dV, SdpaBwdOptions<float>{}.setMask(&wrongKv).setDBias(&dBias)),
        std::invalid_argument);

    const auto expectAttnMaskThrow = [&](const SdpaBwdOptions<float>& options) {
        try
        {
            CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV, options);
            ADD_FAILURE() << "expected std::invalid_argument";
        }
        catch(const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("attnMask"), std::string::npos) << e.what();
        }
    };
    const Tensor<float> wrongSq({1, 2, 4, 5}); // Sq + 1, neither 3 nor 1
    expectAttnMaskThrow(SdpaBwdOptions<float>{}.setMask(&wrongSq));
    const Tensor<float> rankFive({1, 1, 2, 3, 5});
    expectAttnMaskThrow(SdpaBwdOptions<float>{}.setMask(&rankFive));
    const Tensor<float> rankZero(std::vector<int64_t>{});
    expectAttnMaskThrow(SdpaBwdOptions<float>{}.setMask(&rankZero));
}

TEST(TestCpuFpReferenceSdpaBwd, BackwardBatchMismatch)
{
    const Tensor<float> q({2, 1, 4, 8});
    const Tensor<float> k({2, 1, 4, 8});
    const Tensor<float> v({2, 1, 4, 8});
    const Tensor<float> o({2, 1, 4, 8});
    const Tensor<float> dO({2, 1, 4, 8});
    Tensor<float> dQ({2, 1, 4, 8});
    Tensor<float> dK({1, 1, 4, 8}); // batch=1 instead of batch=2
    Tensor<float> dV({2, 1, 4, 8});

    EXPECT_THROW(CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV), std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaBwd, BackwardHeadDimMismatch)
{
    const Tensor<float> q({1, 1, 4, 8});
    const Tensor<float> k({1, 1, 4, 16}); // D=16 instead of D=8
    const Tensor<float> v({1, 1, 4, 8});
    const Tensor<float> o({1, 1, 4, 8});
    const Tensor<float> dO({1, 1, 4, 8});
    Tensor<float> dQ({1, 1, 4, 8});
    Tensor<float> dK({1, 1, 4, 16});
    Tensor<float> dV({1, 1, 4, 8});

    EXPECT_THROW(CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV), std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaBwd, BackwardGqaNotDivisibleK)
{
    // H_q=3 is not divisible by H_k=2
    const Tensor<float> q({1, 3, 4, 8});
    const Tensor<float> k({1, 2, 4, 8});
    const Tensor<float> v({1, 1, 4, 8});
    const Tensor<float> o({1, 3, 4, 8});
    const Tensor<float> dO({1, 3, 4, 8});
    Tensor<float> dQ({1, 3, 4, 8});
    Tensor<float> dK({1, 2, 4, 8});
    Tensor<float> dV({1, 1, 4, 8});

    EXPECT_THROW(CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV), std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaBwd, BackwardGqaNotDivisibleV)
{
    // H_q=4 is not divisible by H_v=3
    const Tensor<float> q({1, 4, 4, 8});
    const Tensor<float> k({1, 2, 4, 8});
    const Tensor<float> v({1, 3, 4, 8});
    const Tensor<float> o({1, 4, 4, 8});
    const Tensor<float> dO({1, 4, 4, 8});
    Tensor<float> dQ({1, 4, 4, 8});
    Tensor<float> dK({1, 2, 4, 8});
    Tensor<float> dV({1, 3, 4, 8});

    EXPECT_THROW(CpuFpReferenceSdpa::backward(q, k, v, o, dO, dQ, dK, dV), std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaBwd, BackwardLseWrongRank)
{
    Tensor<float> q({1, 1, 4, 8});
    Tensor<float> k({1, 1, 4, 8});
    Tensor<float> v({1, 1, 4, 8});
    Tensor<float> o({1, 1, 4, 8});
    Tensor<float> dO({1, 1, 4, 8});
    Tensor<float> dQ({1, 1, 4, 8});
    Tensor<float> dK({1, 1, 4, 8});
    Tensor<float> dV({1, 1, 4, 8});
    Tensor<float> lseWrong({1, 1, 4}); // rank-3 instead of rank-4

    q.fillWithRandomValues(-1.0f, 1.0f, 700);
    k.fillWithRandomValues(-1.0f, 1.0f, 701);
    v.fillWithRandomValues(-1.0f, 1.0f, 702);
    dO.fillWithValue(1.0f);

    CpuFpReferenceSdpa::forward(q, k, v, o);

    EXPECT_THROW(CpuFpReferenceSdpa::backward(
                     q, k, v, o, dO, dQ, dK, dV, SdpaBwdOptions<float>{}.setLse(&lseWrong)),
                 std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaBwd, BackwardLseWrongShape)
{
    Tensor<float> q({2, 4, 16, 8});
    Tensor<float> k({2, 4, 16, 8});
    Tensor<float> v({2, 4, 16, 8});
    Tensor<float> o({2, 4, 16, 8});
    Tensor<float> dO({2, 4, 16, 8});
    Tensor<float> dQ({2, 4, 16, 8});
    Tensor<float> dK({2, 4, 16, 8});
    Tensor<float> dV({2, 4, 16, 8});
    Tensor<float> lseWrong({2, 4, 8, 1}); // Sq=8 instead of Sq=16

    q.fillWithRandomValues(-1.0f, 1.0f, 710);
    k.fillWithRandomValues(-1.0f, 1.0f, 711);
    v.fillWithRandomValues(-1.0f, 1.0f, 712);
    dO.fillWithValue(1.0f);

    CpuFpReferenceSdpa::forward(q, k, v, o);

    EXPECT_THROW(CpuFpReferenceSdpa::backward(
                     q, k, v, o, dO, dQ, dK, dV, SdpaBwdOptions<float>{}.setLse(&lseWrong)),
                 std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Backward mask tests: full leftBound / rightBound / topLeftAlignment support
// ---------------------------------------------------------------------------
//
// Validates that the new full-signature backward() correctly handles all mask
// types by comparing analytical gradients against finite-difference numerical
// gradients computed from the forward pass.

TEST(TestCpuFpReferenceSdpaGradCheck, BottomRightCausalMask)
{
    // BOTTOM_RIGHT_CAUSAL: leftBound=-1, rightBound=0, topLeftAlignment=false
    // [B=1, H=1, Sq=3, Skv=5, D=4, Dv=4]  (Skv > Sq to exercise BR offset)
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 1;
    constexpr int64_t SEQ_Q = 3;
    constexpr int64_t SEQ_KV = 5;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 8100);
    k.fillWithRandomValues(-0.5f, 0.5f, 8101);
    v.fillWithRandomValues(-0.5f, 0.5f, 8102);
    dO.fillWithRandomValues(-0.5f, 0.5f, 8103);

    const TensorBase<float>* noMask = nullptr;
    constexpr int64_t LEFT_BOUND = -1;
    constexpr int64_t RIGHT_BOUND = 0;
    constexpr bool TOP_ANCHORED = false;

    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    Tensor<float> dQ({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (BR causal)");
    checkGradient(k, dK, {BATCH, HEADS, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (BR causal)");
    checkGradient(v, dV, {BATCH, HEADS, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (BR causal)");
}

TEST(TestCpuFpReferenceSdpaGradCheck, WindowMaskSymmetricTopLeft)
{
    // WINDOW_GENERIC: symmetric window (leftBound=1, rightBound=1) with top-left alignment
    // [B=1, H=1, Sq=4, Skv=4, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 1;
    constexpr int64_t SEQ_Q = 4;
    constexpr int64_t SEQ_KV = 4;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 8200);
    k.fillWithRandomValues(-0.5f, 0.5f, 8201);
    v.fillWithRandomValues(-0.5f, 0.5f, 8202);
    dO.fillWithRandomValues(-0.5f, 0.5f, 8203);

    const TensorBase<float>* noMask = nullptr;
    constexpr int64_t LEFT_BOUND = 1;
    constexpr int64_t RIGHT_BOUND = 1;
    constexpr bool TOP_ANCHORED = true;

    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    Tensor<float> dQ({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (window TL sym)");
    checkGradient(k, dK, {BATCH, HEADS, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (window TL sym)");
    checkGradient(v, dV, {BATCH, HEADS, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (window TL sym)");
}

TEST(TestCpuFpReferenceSdpaGradCheck, WindowMaskAsymmetricBottomRight)
{
    // WINDOW_GENERIC: asymmetric window (leftBound=2, rightBound=1) with bottom-right alignment
    // [B=1, H=1, Sq=4, Skv=5, D=4, Dv=4]  (Skv > Sq to exercise BR offset)
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 1;
    constexpr int64_t SEQ_Q = 4;
    constexpr int64_t SEQ_KV = 5;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 8300);
    k.fillWithRandomValues(-0.5f, 0.5f, 8301);
    v.fillWithRandomValues(-0.5f, 0.5f, 8302);
    dO.fillWithRandomValues(-0.5f, 0.5f, 8303);

    const TensorBase<float>* noMask = nullptr;
    constexpr int64_t LEFT_BOUND = 2;
    constexpr int64_t RIGHT_BOUND = 1;
    constexpr bool TOP_ANCHORED = false;

    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    Tensor<float> dQ({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (window BR asym)");
    checkGradient(k, dK, {BATCH, HEADS, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (window BR asym)");
    checkGradient(v, dV, {BATCH, HEADS, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (window BR asym)");
}

TEST(TestCpuFpReferenceSdpaGradCheck, WindowMaskLargerSq)
{
    // WINDOW_GENERIC with Sq > Skv to test edge where some rows are fully masked
    // [B=1, H=1, Sq=5, Skv=3, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS = 1;
    constexpr int64_t SEQ_Q = 5;
    constexpr int64_t SEQ_KV = 3;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 8400);
    k.fillWithRandomValues(-0.5f, 0.5f, 8401);
    v.fillWithRandomValues(-0.5f, 0.5f, 8402);
    dO.fillWithRandomValues(-0.5f, 0.5f, 8403);

    const TensorBase<float>* noMask = nullptr;
    constexpr int64_t LEFT_BOUND = 1;
    constexpr int64_t RIGHT_BOUND = 1;
    constexpr bool TOP_ANCHORED = false;

    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    Tensor<float> dQ({BATCH, HEADS, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (window BR Sq>Skv)");
    checkGradient(k, dK, {BATCH, HEADS, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (window BR Sq>Skv)");
    checkGradient(v, dV, {BATCH, HEADS, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (window BR Sq>Skv)");
}

TEST(TestCpuFpReferenceSdpaGradCheck, GQABottomRightCausalMask)
{
    // Combined: GQA + bottom-right causal mask
    // [B=1, H_q=4, H_kv=2, Sq=3, Skv=5, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS_Q = 4;
    constexpr int64_t HEADS_KV = 2;
    constexpr int64_t SEQ_Q = 3;
    constexpr int64_t SEQ_KV = 5;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 8500);
    k.fillWithRandomValues(-0.5f, 0.5f, 8501);
    v.fillWithRandomValues(-0.5f, 0.5f, 8502);
    dO.fillWithRandomValues(-0.5f, 0.5f, 8503);

    const TensorBase<float>* noMask = nullptr;
    constexpr int64_t LEFT_BOUND = -1;
    constexpr int64_t RIGHT_BOUND = 0;
    constexpr bool TOP_ANCHORED = false;

    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    Tensor<float> dQ({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS_Q, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (GQA+BR causal)");
    checkGradient(k, dK, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (GQA+BR causal)");
    checkGradient(v, dV, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (GQA+BR causal)");
}

TEST(TestCpuFpReferenceSdpaGradCheck, GQAWindowMask)
{
    // Combined: GQA + window mask (leftBound=1, rightBound=2, topLeftAlignment=true)
    // [B=1, H_q=4, H_kv=1, Sq=4, Skv=4, D=4, Dv=4]
    constexpr int64_t BATCH = 1;
    constexpr int64_t HEADS_Q = 4;
    constexpr int64_t HEADS_KV = 1;
    constexpr int64_t SEQ_Q = 4;
    constexpr int64_t SEQ_KV = 4;
    constexpr int64_t HEAD_DIM = 4;
    constexpr int64_t HEAD_DIM_V = 4;

    Tensor<float> q({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> k({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> v({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V});
    Tensor<float> o({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM_V});
    Tensor<float> dO({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM_V});

    q.fillWithRandomValues(-0.5f, 0.5f, 8600);
    k.fillWithRandomValues(-0.5f, 0.5f, 8601);
    v.fillWithRandomValues(-0.5f, 0.5f, 8602);
    dO.fillWithRandomValues(-0.5f, 0.5f, 8603);

    const TensorBase<float>* noMask = nullptr;
    constexpr int64_t LEFT_BOUND = 1;
    constexpr int64_t RIGHT_BOUND = 2;
    constexpr bool TOP_ANCHORED = true;

    CpuFpReferenceSdpa::forward(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    Tensor<float> dQ({BATCH, HEADS_Q, SEQ_Q, HEAD_DIM});
    Tensor<float> dK({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM});
    Tensor<float> dV({BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V});
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQ,
        dK,
        dV,
        SdpaBwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    const auto fwdLoss = [&]() -> double {
        CpuFpReferenceSdpa::forward(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));
        return computeDotProductLoss(dO, o);
    };

    checkGradient(q, dQ, {BATCH, HEADS_Q, SEQ_Q, HEAD_DIM}, fwdLoss, "dQ (GQA+window)");
    checkGradient(k, dK, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM}, fwdLoss, "dK (GQA+window)");
    checkGradient(v, dV, {BATCH, HEADS_KV, SEQ_KV, HEAD_DIM_V}, fwdLoss, "dV (GQA+window)");
}

TEST(TestCpuFpReferenceSdpaBwdFp32, BackwardWithLSEAndWindowMask)
{
    // Verifies LSE-based backward and scratch backward produce identical results
    // when a window mask is applied.
    // [B=1, H=2, Sq=4, Skv=4, D=4, Dv=4]
    Tensor<float> q({1, 2, 4, 4});
    Tensor<float> k({1, 2, 4, 4});
    Tensor<float> v({1, 2, 4, 4});
    Tensor<float> o({1, 2, 4, 4});
    Tensor<float> lse({1, 2, 4, 1});
    Tensor<float> dO({1, 2, 4, 4});
    Tensor<float> dQWithLse({1, 2, 4, 4});
    Tensor<float> dKWithLse({1, 2, 4, 4});
    Tensor<float> dVWithLse({1, 2, 4, 4});
    Tensor<float> dQNoLse({1, 2, 4, 4});
    Tensor<float> dKNoLse({1, 2, 4, 4});
    Tensor<float> dVNoLse({1, 2, 4, 4});

    q.fillWithRandomValues(-1.0f, 1.0f, 8700);
    k.fillWithRandomValues(-1.0f, 1.0f, 8701);
    v.fillWithRandomValues(-1.0f, 1.0f, 8702);
    dO.fillWithRandomValues(-1.0f, 1.0f, 8703);

    const TensorBase<float>* noMask = nullptr;
    constexpr int64_t LEFT_BOUND = 1;
    constexpr int64_t RIGHT_BOUND = 1;
    constexpr bool TOP_ANCHORED = true;

    // Forward pass with LSE and window mask
    CpuFpReferenceSdpa::forward(q,
                                k,
                                v,
                                o,
                                SdpaFwdOptions<float>{}
                                    .setMask(noMask)
                                    .setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED)
                                    .setLse(&lse));

    // Backward WITH LSE
    CpuFpReferenceSdpa::backward(q,
                                 k,
                                 v,
                                 o,
                                 dO,
                                 dQWithLse,
                                 dKWithLse,
                                 dVWithLse,
                                 SdpaBwdOptions<float>{}.setLse(&lse).setMask(noMask).setBand(
                                     LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    // Backward WITHOUT LSE (recompute from scratch)
    CpuFpReferenceSdpa::backward(
        q,
        k,
        v,
        o,
        dO,
        dQNoLse,
        dKNoLse,
        dVNoLse,
        SdpaBwdOptions<float>{}.setMask(noMask).setBand(LEFT_BOUND, RIGHT_BOUND, TOP_ANCHORED));

    const float tol = 1e-5f;
    for(int h = 0; h < 2; ++h)
    {
        for(int sq = 0; sq < 4; ++sq)
        {
            for(int d = 0; d < 4; ++d)
            {
                EXPECT_NEAR(
                    dQWithLse.getHostValue(0, h, sq, d), dQNoLse.getHostValue(0, h, sq, d), tol)
                    << "dQ mismatch at h=" << h << ", sq=" << sq << ", d=" << d;
                EXPECT_NEAR(
                    dKWithLse.getHostValue(0, h, sq, d), dKNoLse.getHostValue(0, h, sq, d), tol)
                    << "dK mismatch at h=" << h << ", sq=" << sq << ", d=" << d;
                EXPECT_NEAR(
                    dVWithLse.getHostValue(0, h, sq, d), dVNoLse.getHostValue(0, h, sq, d), tol)
                    << "dV mismatch at h=" << h << ", sq=" << sq << ", d=" << d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FP8 + descale forward tests
//
// The FP8 forward reference decodes fp8 inputs to float and applies per-tensor
// (or per-KV-head) descales: Q/K descales fold into the pre-softmax scores and
// V descale scales the output. This mirrors AITER's fp8 forward contract, which
// only descales Q/K/V (no softmax/output requantization). These tests verify
// that running the descale-aware fp8 path is equivalent to first dequantizing the
// inputs into float and running the plain (descale-free) reference.
// ---------------------------------------------------------------------------

TEST(TestCpuFpReferenceSdpaFp8, PerTensorDescaleMatchesDequantizedInputs)
{
    const int64_t batch = 1;
    const int64_t numHeads = 1;
    const int64_t seqQ = 2;
    const int64_t seqKv = 2;
    const int64_t headDim = 2;
    const int64_t headDimV = 2;

    Tensor<fp8_e4m3> q({batch, numHeads, seqQ, headDim});
    Tensor<fp8_e4m3> k({batch, numHeads, seqKv, headDim});
    Tensor<fp8_e4m3> v({batch, numHeads, seqKv, headDimV});
    Tensor<bfloat16> o({batch, numHeads, seqQ, headDimV});

    // Values exactly representable in fp8_e4m3 (small multiples of powers of two),
    // so the only numerical difference between the two paths is descale ordering.
    const std::array<float, 4> qVals = {0.5f, -0.25f, 1.0f, 0.75f};
    const std::array<float, 4> kVals = {0.25f, 0.5f, -0.5f, 1.0f};
    const std::array<float, 4> vVals = {1.0f, -1.0f, 0.5f, 0.25f};

    for(int64_t i = 0; i < seqQ; ++i)
    {
        for(int64_t j = 0; j < headDim; ++j)
        {
            const auto flat = static_cast<size_t>(i * headDim + j);
            q.setHostValue(safeTestTypeCast<fp8_e4m3>(qVals[flat]), 0, 0, i, j);
            k.setHostValue(safeTestTypeCast<fp8_e4m3>(kVals[flat]), 0, 0, i, j);
            v.setHostValue(safeTestTypeCast<fp8_e4m3>(vVals[flat]), 0, 0, i, j);
        }
    }

    const float descaleQValue = 2.0f; // exactly representable
    const float descaleKValue = 3.0f;
    const float descaleVValue = 4.0f;
    Tensor<float> descaleQ({1});
    Tensor<float> descaleK({1});
    Tensor<float> descaleV({1});
    descaleQ.setHostValue(descaleQValue, 0);
    descaleK.setHostValue(descaleKValue, 0);
    descaleV.setHostValue(descaleVValue, 0);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<fp8_e4m3, fp8_e4m3, fp8_e4m3, bfloat16, float>(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setDescales(&descaleQ, &descaleK, &descaleV));

    // Reference: dequantize inputs to float (decode(fp8) * descale), then run the
    // plain reference with no descale.
    Tensor<float> qF({batch, numHeads, seqQ, headDim});
    Tensor<float> kF({batch, numHeads, seqKv, headDim});
    Tensor<float> vF({batch, numHeads, seqKv, headDimV});
    Tensor<bfloat16> oExpected({batch, numHeads, seqQ, headDimV});
    for(int64_t i = 0; i < seqQ; ++i)
    {
        for(int64_t j = 0; j < headDim; ++j)
        {
            qF.setHostValue(
                static_cast<float>(q.getHostValue(0, 0, i, j)) * descaleQValue, 0, 0, i, j);
            kF.setHostValue(
                static_cast<float>(k.getHostValue(0, 0, i, j)) * descaleKValue, 0, 0, i, j);
            vF.setHostValue(
                static_cast<float>(v.getHostValue(0, 0, i, j)) * descaleVValue, 0, 0, i, j);
        }
    }
    CpuFpReferenceSdpa::forward<float, float, float, bfloat16, float>(qF, kF, vF, oExpected);

    const float tol = 1e-2f; // BF16 output precision
    for(int64_t i = 0; i < seqQ; ++i)
    {
        for(int64_t j = 0; j < headDimV; ++j)
        {
            EXPECT_NEAR(static_cast<float>(o.getHostValue(0, 0, i, j)),
                        static_cast<float>(oExpected.getHostValue(0, 0, i, j)),
                        tol)
                << "mismatch at (sq=" << i << ", dv=" << j << ")";
        }
    }
}

TEST(TestCpuFpReferenceSdpaFp8, PerKvHeadDescaleMatchesDequantizedInputs)
{
    // Two independent heads (no GQA) with distinct per-head descales exercises the
    // rank-2 [B, H_kv] descale path and its KV-head indexing.
    const int64_t batch = 1;
    const int64_t numHeads = 2;
    const int64_t seqQ = 2;
    const int64_t seqKv = 2;
    const int64_t headDim = 2;
    const int64_t headDimV = 2;

    Tensor<fp8_e4m3> q({batch, numHeads, seqQ, headDim});
    Tensor<fp8_e4m3> k({batch, numHeads, seqKv, headDim});
    Tensor<fp8_e4m3> v({batch, numHeads, seqKv, headDimV});
    Tensor<bfloat16> o({batch, numHeads, seqQ, headDimV});

    q.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    k.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.25f));
    // Distinct V per head so a wrong head index would be detected.
    v.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    v.setHostValue(safeTestTypeCast<fp8_e4m3>(1.0f), 0, 1, 0, 0);

    const std::array<float, 2> descaleQPerHead = {2.0f, 0.5f};
    const std::array<float, 2> descaleKPerHead = {1.0f, 4.0f};
    const std::array<float, 2> descaleVPerHead = {2.0f, 0.25f};
    Tensor<float> descaleQ({batch, numHeads, 1, 1});
    Tensor<float> descaleK({batch, numHeads, 1, 1});
    Tensor<float> descaleV({batch, numHeads, 1, 1});
    for(int64_t h = 0; h < numHeads; ++h)
    {
        descaleQ.setHostValue(descaleQPerHead[static_cast<size_t>(h)], 0, h, 0, 0);
        descaleK.setHostValue(descaleKPerHead[static_cast<size_t>(h)], 0, h, 0, 0);
        descaleV.setHostValue(descaleVPerHead[static_cast<size_t>(h)], 0, h, 0, 0);
    }

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<fp8_e4m3, fp8_e4m3, fp8_e4m3, bfloat16, float>(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setDescales(&descaleQ, &descaleK, &descaleV));

    Tensor<float> qF({batch, numHeads, seqQ, headDim});
    Tensor<float> kF({batch, numHeads, seqKv, headDim});
    Tensor<float> vF({batch, numHeads, seqKv, headDimV});
    Tensor<bfloat16> oExpected({batch, numHeads, seqQ, headDimV});
    for(int64_t h = 0; h < numHeads; ++h)
    {
        for(int64_t s = 0; s < seqQ; ++s)
        {
            for(int64_t d = 0; d < headDim; ++d)
            {
                qF.setHostValue(static_cast<float>(q.getHostValue(0, h, s, d))
                                    * descaleQPerHead[static_cast<size_t>(h)],
                                0,
                                h,
                                s,
                                d);
                kF.setHostValue(static_cast<float>(k.getHostValue(0, h, s, d))
                                    * descaleKPerHead[static_cast<size_t>(h)],
                                0,
                                h,
                                s,
                                d);
                vF.setHostValue(static_cast<float>(v.getHostValue(0, h, s, d))
                                    * descaleVPerHead[static_cast<size_t>(h)],
                                0,
                                h,
                                s,
                                d);
            }
        }
    }
    CpuFpReferenceSdpa::forward<float, float, float, bfloat16, float>(qF, kF, vF, oExpected);

    const float tol = 1e-2f;
    for(int64_t h = 0; h < numHeads; ++h)
    {
        for(int64_t s = 0; s < seqQ; ++s)
        {
            for(int64_t d = 0; d < headDimV; ++d)
            {
                EXPECT_NEAR(static_cast<float>(o.getHostValue(0, h, s, d)),
                            static_cast<float>(oExpected.getHostValue(0, h, s, d)),
                            tol)
                    << "mismatch at (h=" << h << ", sq=" << s << ", dv=" << d << ")";
            }
        }
    }
}

TEST(TestCpuFpReferenceSdpaFp8, GqaPerKvHeadDescaleMatchesDequantizedInputs)
{
    // Real GQA (H_q > H_kv): the descale is shaped [B, H_kv] and is indexed by the
    // KV head each query head maps to (query head h -> h / (H_q / H_kv)). Distinct
    // per-KV-head descales make an incorrect (query-head) indexing diverge, and the
    // [B, H_kv] shape would be out of range if indexed by query head — so this test
    // locks in AITER's [b, h_k] indexing contract, which H_q == H_kv cases cannot.
    const int64_t batch = 1;
    const int64_t numHeadsQ = 4;
    const int64_t numHeadsKv = 2; // GQA ratio 2
    const int64_t seqQ = 2;
    const int64_t seqKv = 2;
    const int64_t headDim = 2;
    const int64_t headDimV = 2;
    const int64_t groupsPerKv = numHeadsQ / numHeadsKv;

    Tensor<fp8_e4m3> q({batch, numHeadsQ, seqQ, headDim});
    Tensor<fp8_e4m3> k({batch, numHeadsKv, seqKv, headDim});
    Tensor<fp8_e4m3> v({batch, numHeadsKv, seqKv, headDimV});
    Tensor<bfloat16> o({batch, numHeadsQ, seqQ, headDimV});

    q.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    k.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    v.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    // Vary V across KV heads so a wrong per-head descale is observable in the output.
    v.setHostValue(safeTestTypeCast<fp8_e4m3>(1.0f), 0, 1, 0, 0);

    const std::array<float, 2> dq = {2.0f, 0.5f}; // indexed by KV head
    const std::array<float, 2> dk = {1.0f, 4.0f};
    const std::array<float, 2> dv = {2.0f, 0.25f};
    Tensor<float> descaleQ({batch, numHeadsKv, 1, 1});
    Tensor<float> descaleK({batch, numHeadsKv, 1, 1});
    Tensor<float> descaleV({batch, numHeadsKv, 1, 1});
    for(int64_t hk = 0; hk < numHeadsKv; ++hk)
    {
        descaleQ.setHostValue(dq[static_cast<size_t>(hk)], 0, hk, 0, 0);
        descaleK.setHostValue(dk[static_cast<size_t>(hk)], 0, hk, 0, 0);
        descaleV.setHostValue(dv[static_cast<size_t>(hk)], 0, hk, 0, 0);
    }

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<fp8_e4m3, fp8_e4m3, fp8_e4m3, bfloat16, float>(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}.setMask(noMask).setDescales(&descaleQ, &descaleK, &descaleV));

    // Reference: dequantize with descale indexed by KV head, then run descale-free.
    Tensor<float> qF({batch, numHeadsQ, seqQ, headDim});
    Tensor<float> kF({batch, numHeadsKv, seqKv, headDim});
    Tensor<float> vF({batch, numHeadsKv, seqKv, headDimV});
    Tensor<bfloat16> oExpected({batch, numHeadsQ, seqQ, headDimV});
    for(int64_t h = 0; h < numHeadsQ; ++h)
    {
        const int64_t kvHead = h / groupsPerKv;
        for(int64_t s = 0; s < seqQ; ++s)
        {
            for(int64_t d = 0; d < headDim; ++d)
            {
                qF.setHostValue(static_cast<float>(q.getHostValue(0, h, s, d))
                                    * dq[static_cast<size_t>(kvHead)],
                                0,
                                h,
                                s,
                                d);
            }
        }
    }
    for(int64_t hk = 0; hk < numHeadsKv; ++hk)
    {
        for(int64_t s = 0; s < seqKv; ++s)
        {
            for(int64_t d = 0; d < headDim; ++d)
            {
                kF.setHostValue(static_cast<float>(k.getHostValue(0, hk, s, d))
                                    * dk[static_cast<size_t>(hk)],
                                0,
                                hk,
                                s,
                                d);
                vF.setHostValue(static_cast<float>(v.getHostValue(0, hk, s, d))
                                    * dv[static_cast<size_t>(hk)],
                                0,
                                hk,
                                s,
                                d);
            }
        }
    }
    CpuFpReferenceSdpa::forward<float, float, float, bfloat16, float>(qF, kF, vF, oExpected);

    const float tol = 1e-2f;
    for(int64_t h = 0; h < numHeadsQ; ++h)
    {
        for(int64_t s = 0; s < seqQ; ++s)
        {
            for(int64_t d = 0; d < headDimV; ++d)
            {
                EXPECT_NEAR(static_cast<float>(o.getHostValue(0, h, s, d)),
                            static_cast<float>(oExpected.getHostValue(0, h, s, d)),
                            tol)
                    << "mismatch at (h=" << h << ", sq=" << s << ", dv=" << d << ")";
            }
        }
    }
}

TEST(TestCpuFpReferenceSdpaFp8, DescalesComposeWithCausalBand)
{
    // fp8 Q/K/V descales under a top-left causal band, against a closed form. Every value is
    // exact in fp8_e4m3. With descales (2, 3, 4), D = 2 and the default scale of 1, the score
    // of key j is 2 * (0.5 * 2) * (k_j * 3) = 6 * k_j. Row 0 sees key 0 only, so
    // O[0] = v_0 * 4; row 1 sees both keys. Dropping a descale or the band changes both rows.
    const int64_t seqQ = 2;
    const int64_t seqKv = 2;
    const int64_t headDim = 2;

    Tensor<fp8_e4m3> q({1, 1, seqQ, headDim});
    Tensor<fp8_e4m3> k({1, 1, seqKv, headDim});
    Tensor<fp8_e4m3> v({1, 1, seqKv, headDim});
    Tensor<bfloat16> o({1, 1, seqQ, headDim});
    q.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    const std::array<float, 2> kRow = {0.25f, 0.5f};
    const std::array<float, 2> vRow = {0.75f, 0.25f};
    for(int64_t j = 0; j < seqKv; ++j)
    {
        for(int64_t d = 0; d < headDim; ++d)
        {
            k.setHostValue(safeTestTypeCast<fp8_e4m3>(kRow[static_cast<size_t>(j)]), 0, 0, j, d);
            v.setHostValue(safeTestTypeCast<fp8_e4m3>(vRow[static_cast<size_t>(j)]), 0, 0, j, d);
        }
    }

    Tensor<float> descaleQ({1});
    Tensor<float> descaleK({1});
    Tensor<float> descaleV({1});
    descaleQ.fillWithValue(2.0f);
    descaleK.fillWithValue(3.0f);
    descaleV.fillWithValue(4.0f);

    const TensorBase<float>* noMask = nullptr;
    CpuFpReferenceSdpa::forward<fp8_e4m3, fp8_e4m3, fp8_e4m3, bfloat16, float>(
        q,
        k,
        v,
        o,
        SdpaFwdOptions<float>{}
            .setMask(noMask)
            .setBand(-1, 0, true)
            .setDescales(&descaleQ, &descaleK, &descaleV));

    const double slope = 6.0;
    const auto k0 = static_cast<double>(kRow[0]);
    const auto k1 = static_cast<double>(kRow[1]);
    const auto v0 = static_cast<double>(vRow[0]);
    const auto v1 = static_cast<double>(vRow[1]);
    const double p1 = 1.0 / (1.0 + std::exp(slope * (k0 - k1)));
    const std::array<double, 2> expected = {4.0 * v0, 4.0 * ((1.0 - p1) * v0 + p1 * v1)};
    // bf16 output: half an ulp at 3.0 is 2^-7.
    const float tol = 1e-2f;
    for(int64_t s = 0; s < seqQ; ++s)
    {
        for(int64_t d = 0; d < headDim; ++d)
        {
            EXPECT_NEAR(static_cast<float>(o.getHostValue(0, 0, s, d)),
                        static_cast<float>(expected[static_cast<size_t>(s)]),
                        tol)
                << "mismatch at (sq=" << s << ", dv=" << d << ")";
        }
    }
}

TEST(TestCpuFpReferenceSdpaFp8, RejectsMismatchedRank4DescaleShape)
{
    // A non-scalar descale must be rank-4 [B, H_kv, 1, 1]; a mismatched rank-4 shape (or a
    // legacy rank-2 [B, H_kv]) must be rejected up front rather than letting dequantize() read
    // the wrong (or out-of-bounds) descale element.
    const int64_t batch = 1;
    const int64_t numHeads = 2;
    const int64_t seqQ = 2;
    const int64_t seqKv = 2;
    const int64_t headDim = 2;
    const int64_t headDimV = 2;
    Tensor<fp8_e4m3> q({batch, numHeads, seqQ, headDim});
    Tensor<fp8_e4m3> k({batch, numHeads, seqKv, headDim});
    Tensor<fp8_e4m3> v({batch, numHeads, seqKv, headDimV});
    Tensor<bfloat16> o({batch, numHeads, seqQ, headDimV});
    q.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    k.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    v.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));

    const TensorBase<float>* noMask = nullptr;
    const auto runWith = [&](const TensorBase<float>* descaleQ) {
        CpuFpReferenceSdpa::forward<fp8_e4m3, fp8_e4m3, fp8_e4m3, bfloat16, float>(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setDescales(descaleQ, nullptr, nullptr));
    };

    // Rank-4 but shape [2, 3, 1, 1] != [batch=1, numHeadsKv=2, 1, 1].
    Tensor<float> descaleBadRank4({2, 3, 1, 1});
    descaleBadRank4.fillWithValue(1.0f);
    EXPECT_THROW(runWith(&descaleBadRank4), std::invalid_argument);

    // Legacy rank-2 [B, H_kv] is no longer accepted (hipDNN uses equal-rank [B, H_kv, 1, 1]).
    Tensor<float> descaleRank2({batch, numHeads});
    descaleRank2.fillWithValue(1.0f);
    EXPECT_THROW(runWith(&descaleRank2), std::invalid_argument);
}

TEST(TestCpuFpReferenceSdpaFp8, InvalidDescaleShapeThrows)
{
    const int64_t batch = 1;
    const int64_t numHeads = 1;
    const int64_t seqQ = 2;
    const int64_t seqKv = 2;
    const int64_t headDim = 2;
    const int64_t headDimV = 2;
    Tensor<fp8_e4m3> q({batch, numHeads, seqQ, headDim});
    Tensor<fp8_e4m3> k({batch, numHeads, seqKv, headDim});
    Tensor<fp8_e4m3> v({batch, numHeads, seqKv, headDimV});
    Tensor<bfloat16> o({batch, numHeads, seqQ, headDimV});
    q.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    k.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    v.fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));

    // Rank-1 with more than one element is neither per-tensor nor [B, H_kv, 1, 1].
    Tensor<float> descaleBad({2});
    descaleBad.fillWithValue(1.0f);

    const TensorBase<float>* noMask = nullptr;
    EXPECT_THROW(
        (CpuFpReferenceSdpa::forward<fp8_e4m3, fp8_e4m3, fp8_e4m3, bfloat16, float>(
            q,
            k,
            v,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setDescales(&descaleBad, nullptr, nullptr))),
        std::invalid_argument);
}

// dequantize() walks K's and V's own batch while a per-(batch, KV-head) descale is sized by Q's
// batch, so a K or V batch other than Q's is rejected before any descale is read.
TEST(TestCpuFpReferenceSdpaFp8, DescaleWithKvBatchMismatchThrows)
{
    const int64_t batch = 1;
    const int64_t numHeads = 2;
    const int64_t seqQ = 2;
    const int64_t seqKv = 2;
    const int64_t headDim = 2;
    const int64_t headDimV = 2;
    Tensor<fp8_e4m3> q({batch, numHeads, seqQ, headDim});
    Tensor<fp8_e4m3> k({batch, numHeads, seqKv, headDim});
    Tensor<fp8_e4m3> v({batch, numHeads, seqKv, headDimV});
    Tensor<fp8_e4m3> kWideBatch({batch + 1, numHeads, seqKv, headDim});
    Tensor<fp8_e4m3> vWideBatch({batch + 1, numHeads, seqKv, headDimV});
    Tensor<bfloat16> o({batch, numHeads, seqQ, headDimV});
    for(auto* t : {&q, &k, &v, &kWideBatch, &vWideBatch})
    {
        t->fillWithValue(safeTestTypeCast<fp8_e4m3>(0.5f));
    }

    // Per-(batch, KV-head) [B, H_kv, 1, 1], sized by Q's batch.
    Tensor<float> descale({batch, numHeads, 1, 1});
    descale.fillWithValue(1.0f);

    const TensorBase<float>* noMask = nullptr;
    const auto runWith = [&](const Tensor<fp8_e4m3>& kIn, const Tensor<fp8_e4m3>& vIn) {
        CpuFpReferenceSdpa::forward<fp8_e4m3, fp8_e4m3, fp8_e4m3, bfloat16, float>(
            q,
            kIn,
            vIn,
            o,
            SdpaFwdOptions<float>{}.setMask(noMask).setDescales(&descale, &descale, &descale));
    };
    const auto expectBatchThrow = [&](const Tensor<fp8_e4m3>& kIn, const Tensor<fp8_e4m3>& vIn) {
        try
        {
            runWith(kIn, vIn);
            ADD_FAILURE() << "expected std::invalid_argument";
        }
        catch(const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("batch dimension mismatch"), std::string::npos)
                << e.what();
        }
    };

    expectBatchThrow(kWideBatch, v);
    expectBatchThrow(k, vWideBatch);
    EXPECT_NO_THROW(runWith(k, v));
}
