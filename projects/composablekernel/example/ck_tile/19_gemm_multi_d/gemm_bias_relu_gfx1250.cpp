// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gemm_bias_relu_gfx1250.hpp"
#include "gemm_bias_relu_example.hpp"

int main(int argc, char* argv[])
{
    return gemm_bias_relu::run_example<gemm_bias_relu::Gfx1250>(argc, argv);
}
