// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

struct GemmParams
{
    int M;
    int N;
    int K;
    int batchCount;
};

struct StrideConfig
{
    int strideA;
    int strideB;
    int strideC;
    int batchStrideA;
    int batchStrideB;
    int batchStrideC;
};

TYPED_TEST(TEST_CKTILE_BGEMM_SUITE_NAME, Basic)
{
    std::vector<GemmParams> gemmParams{{256, 256, 256, 1},
                                       {256, 256, 256, 2},
                                       {256, 256, 512, 2},
                                       {256, 256, 128, 2},
                                       {256, 256, 64, 2},
                                       {256, 256, 64, 3},
                                       {256, 256, 64, 4},
                                       {256, 256, 64, 8},
                                       {256, 256, 64, 16}};

    if(ck_tile::get_device_name() != "gfx950")
    {
        gemmParams.push_back({256, 256, 128, 2});
    }

    for(auto& params : gemmParams)
    {
        std::vector<StrideConfig> strideConfigs{{params.K,
                                                 params.N,
                                                 params.N,
                                                 params.M * params.K,
                                                 params.K * params.N,
                                                 params.M * params.N},
                                                {params.K,
                                                 params.K,
                                                 params.N,
                                                 params.M * params.K,
                                                 params.K * params.N,
                                                 params.M * params.N},
                                                {params.M,
                                                 params.N,
                                                 params.N,
                                                 params.M * params.K,
                                                 params.K * params.N,
                                                 params.M * params.N},
                                                {params.M,
                                                 params.K,
                                                 params.N,
                                                 params.M * params.K,
                                                 params.K * params.N,
                                                 params.M * params.N}};

        for(auto& conf : strideConfigs)
        {
            this->Run(params.M,
                      params.N,
                      params.K,
                      conf.strideA,
                      conf.strideB,
                      conf.strideC,
                      conf.batchStrideA,
                      conf.batchStrideB,
                      conf.batchStrideC,
                      params.batchCount);
        }
    }
}

// A batch stride of 0 shares A, B, or both across the batch.
TYPED_TEST(TEST_CKTILE_BGEMM_SUITE_NAME, SharedOperandBatchStrideZero)
{
    const std::vector<GemmParams> gemmParams{{256, 256, 128, 4}, {256, 256, 64, 8}};

    for(const auto& p : gemmParams)
    {
        const int slabA = p.M * p.K;
        const int slabB = p.K * p.N;
        const int slabC = p.M * p.N;

        // Leading strides 0 select the packed stride of each layout.
        this->Run(p.M, p.N, p.K, 0, 0, 0, 0, slabB, slabC, p.batchCount);
        this->Run(p.M, p.N, p.K, 0, 0, 0, slabA, 0, slabC, p.batchCount);
        this->Run(p.M, p.N, p.K, 0, 0, 0, 0, 0, slabC, p.batchCount);
    }
}

// C is written, so batch items must not share it.
TYPED_TEST(TEST_CKTILE_BGEMM_SUITE_NAME, RejectsOverlappingOutput)
{
    const int M = 256;
    const int N = 256;
    const int K = 128;
    EXPECT_THROW(this->Run(M, N, K, 0, 0, 0, M * K, K * N, 0, 4), std::runtime_error);
}
