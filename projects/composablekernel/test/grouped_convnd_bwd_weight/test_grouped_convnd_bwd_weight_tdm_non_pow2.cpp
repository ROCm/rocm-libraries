// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cstdlib>
#include <iostream>
#include <initializer_list>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "ck/ck.hpp"
#include "ck/host_utility/device_prop.hpp"
#include "ck/tensor_operation/gpu/device/convolution_backward_weight_specialization.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/element/element_wise_operation.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_bwd_weight_xdl_waveletmodel_cshuffle_v3.hpp"

#include "ck/library/reference_tensor_operation/cpu/reference_conv_bwd_weight.hpp"
#include "ck/library/utility/algorithm.hpp"
#include "ck/library/utility/check_err.hpp"
#include "ck/library/utility/convolution_parameter.hpp"
#include "ck/library/utility/convolution_host_tensor_descriptor_helper.hpp"
#include "ck/library/utility/device_memory.hpp"
#include "ck/library/utility/host_tensor.hpp"
#include "ck/library/utility/host_tensor_generator.hpp"

static ck::index_t param_mask = 0xffff;

using namespace ck::tensor_layout::convolution;

using F16         = ck::half_t;
using F32         = float;
using PassThrough = ck::tensor_operation::element_wise::PassThrough;

template <ck::index_t... Is>
using S = ck::Sequence<Is...>;

static constexpr auto ConvBwdWeightDefault =
    ck::tensor_operation::device::ConvolutionBackwardWeightSpecialization::Default;

// Device instances that load A with TDM. The last element of the tuple is the instance to run.
template <typename Tuple>
class TestGroupedConvndBwdWeightTdm : public ::testing::Test
{
    protected:
    using InDataType  = std::tuple_element_t<0, Tuple>;
    using WeiDataType = std::tuple_element_t<1, Tuple>;
    using OutDataType = std::tuple_element_t<2, Tuple>;
    using InLayout    = std::tuple_element_t<3, Tuple>;
    using WeiLayout   = std::tuple_element_t<4, Tuple>;
    using OutLayout   = std::tuple_element_t<5, Tuple>;
    using NDimSpatial = std::tuple_element_t<6, Tuple>;
    using Device      = std::tuple_element_t<7, Tuple>;

    std::vector<ck::utils::conv::ConvParam> conv_params;

    void SetUp() override
    {
        if(!ck::is_gfx125_supported())
        {
            GTEST_SKIP() << "TDM instances are only supported on gfx1250";
        }
    }

    bool RunCase(const ck::utils::conv::ConvParam& conv_param)
    {
        const auto in_g_n_c_wis_desc =
            ck::utils::conv::make_input_host_tensor_descriptor_g_n_c_wis_packed<InLayout>(
                conv_param);

        const auto wei_g_k_c_xs_desc =
            ck::utils::conv::make_weight_host_tensor_descriptor_g_k_c_xs_packed<WeiLayout>(
                conv_param);

        const auto out_g_n_k_wos_desc =
            ck::utils::conv::make_output_host_tensor_descriptor_g_n_k_wos_packed<OutLayout>(
                conv_param);

        ck::Tensor<InDataType> in(in_g_n_c_wis_desc);
        ck::Tensor<OutDataType> out(out_g_n_k_wos_desc);
        ck::Tensor<WeiDataType> wei_host(wei_g_k_c_xs_desc);
        ck::Tensor<WeiDataType> wei_device(wei_g_k_c_xs_desc);

        // Small integer values keep every sum exact in the data type
        in.GenerateTensorValue(GeneratorTensor_2<InDataType>{-1, 2});
        out.GenerateTensorValue(GeneratorTensor_2<OutDataType>{-1, 2});

        ck::DeviceMem in_device_buf(sizeof(InDataType) * in.mDesc.GetElementSpaceSize());
        ck::DeviceMem out_device_buf(sizeof(OutDataType) * out.mDesc.GetElementSpaceSize());
        ck::DeviceMem wei_device_buf(sizeof(WeiDataType) * wei_device.mDesc.GetElementSpaceSize());
        in_device_buf.ToDevice(in.mData.data());
        out_device_buf.ToDevice(out.mData.data());
        wei_device_buf.SetZero();

        std::array<ck::index_t, NDimSpatial{} + 3> input_lengths{};
        std::array<ck::index_t, NDimSpatial{} + 3> input_strides{};
        std::array<ck::index_t, NDimSpatial{} + 3> filter_lengths{};
        std::array<ck::index_t, NDimSpatial{} + 3> weights_strides{};
        std::array<ck::index_t, NDimSpatial{} + 3> output_lengths{};
        std::array<ck::index_t, NDimSpatial{} + 3> output_strides{};
        std::array<ck::index_t, NDimSpatial{}> conv_filter_strides{};
        std::array<ck::index_t, NDimSpatial{}> conv_filter_dilations{};
        std::array<ck::index_t, NDimSpatial{}> input_left_pads{};
        std::array<ck::index_t, NDimSpatial{}> input_right_pads{};

        auto copy = [](const auto& x, auto& y) { ck::ranges::copy(x, y.begin()); };

        copy(in_g_n_c_wis_desc.GetLengths(), input_lengths);
        copy(in_g_n_c_wis_desc.GetStrides(), input_strides);
        copy(wei_g_k_c_xs_desc.GetLengths(), filter_lengths);
        copy(wei_g_k_c_xs_desc.GetStrides(), weights_strides);
        copy(out_g_n_k_wos_desc.GetLengths(), output_lengths);
        copy(out_g_n_k_wos_desc.GetStrides(), output_strides);
        copy(conv_param.conv_filter_strides_, conv_filter_strides);
        copy(conv_param.conv_filter_dilations_, conv_filter_dilations);
        copy(conv_param.input_left_pads_, input_left_pads);
        copy(conv_param.input_right_pads_, input_right_pads);

        auto conv = Device{};

        auto argument =
            conv.MakeArgument(static_cast<const InDataType*>(in_device_buf.GetDeviceBuffer()),
                              static_cast<WeiDataType*>(wei_device_buf.GetDeviceBuffer()),
                              static_cast<const OutDataType*>(out_device_buf.GetDeviceBuffer()),
                              input_lengths,
                              input_strides,
                              filter_lengths,
                              weights_strides,
                              output_lengths,
                              output_strides,
                              conv_filter_strides,
                              conv_filter_dilations,
                              input_left_pads,
                              input_right_pads,
                              PassThrough{},
                              PassThrough{},
                              PassThrough{},
                              1);

        if(!conv.IsSupportedArgument(argument))
        {
            std::cout << conv.GetTypeString() << " does not support the case" << std::endl;
            return false;
        }

        conv.MakeInvoker().Run(argument, StreamConfig{nullptr, false});

        auto ref_conv     = ck::tensor_operation::host::ReferenceConvBwdWeight<NDimSpatial{},
                                                                               InDataType,
                                                                               WeiDataType,
                                                                               OutDataType,
                                                                               PassThrough,
                                                                               PassThrough,
                                                                               PassThrough>{};
        auto ref_invoker  = ref_conv.MakeInvoker();
        auto ref_argument = ref_conv.MakeArgument(in,
                                                  wei_host,
                                                  out,
                                                  conv_param.conv_filter_strides_,
                                                  conv_param.conv_filter_dilations_,
                                                  conv_param.input_left_pads_,
                                                  conv_param.input_right_pads_,
                                                  PassThrough{},
                                                  PassThrough{},
                                                  PassThrough{},
                                                  {},
                                                  {},
                                                  {});

        wei_host.SetZero();
        ref_invoker.Run(ref_argument);

        wei_device_buf.FromDevice(wei_device.mData.data());
        return ck::utils::check_err(wei_device, wei_host, conv.GetTypeString() + ": wrong result");
    }

    void Run()
    {
        EXPECT_FALSE(conv_params.empty());
        bool pass = true;

        for(size_t i = 0; i < conv_params.size(); i++)
        {
            if((param_mask & (1 << i)) == 0)
            {
                continue;
            }
            auto& param        = conv_params[i];
            const bool success = RunCase(param);
            pass               = pass && success;
            if(!success)
                std::cout << "Case " << param << " failed!" << std::endl;
        }
        EXPECT_TRUE(pass);
    }
};

// The block tile is NPerBlock = 128 and the TDM tile of A is MPerBlock x K0PerBlock * K1.
// Load and math block sizes are 256.
template <ck::index_t MPerBlock, ck::index_t K0PerBlock, ck::index_t MXdlPerWave>
using TdmDevice =
    ck::tensor_operation::device::DeviceGroupedConvBwdWeight_Xdl_WaveletModel_CShuffleV3<
        2,
        NHWGC,
        GKYXC,
        NHWGK,
        F16,
        F16,
        F16,
        F32,
        PassThrough,
        PassThrough,
        PassThrough,
        ConvBwdWeightDefault,
        1,
        256,
        256,
        MPerBlock,
        128,
        K0PerBlock,
        8,
        16,
        16,
        MXdlPerWave,
        4,
        S<2, 16, 8>,
        S<0, 2, 1>,
        S<0, 2, 1>,
        1,
        8,
        8,
        true,
        S<2, 16, 8>,
        S<0, 2, 1>,
        S<0, 2, 1>,
        1,
        8,
        8,
        true,
        1,
        2,
        S<1, 32, 1, 8>,
        8,
        F16,
        F16,
        1,
        true,
        true>;

// clang-format off
using KernelTypes2d = ::testing::Types<
    // MPerBlock is a power of two
    std::tuple<F16, F16, F16, NHWGC, GKYXC, NHWGK, ck::Number<2>, TdmDevice<128, 128, 4>>,
    // MPerBlock is not a power of two
    std::tuple<F16, F16, F16, NHWGC, GKYXC, NHWGK, ck::Number<2>, TdmDevice< 96, 128, 3>>,
    std::tuple<F16, F16, F16, NHWGC, GKYXC, NHWGK, ck::Number<2>, TdmDevice<160, 128, 5>>,
    std::tuple<F16, F16, F16, NHWGC, GKYXC, NHWGK, ck::Number<2>, TdmDevice<192, 128, 6>>,
    std::tuple<F16, F16, F16, NHWGC, GKYXC, NHWGK, ck::Number<2>, TdmDevice<192,  96, 6>>>;
// clang-format on

template <typename Tuple>
class TestGroupedConvndBwdWeightTdm2d : public TestGroupedConvndBwdWeightTdm<Tuple>
{
};

TYPED_TEST_SUITE(TestGroupedConvndBwdWeightTdm2d, KernelTypes2d);

TYPED_TEST(TestGroupedConvndBwdWeightTdm2d, Test2D)
{
    this->conv_params.clear();

    // K (the GEMM M dimension) is not a power of two and is smaller than, equal to, between and
    // larger than MPerBlock
    this->conv_params.push_back({2, 1, 2, 24, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 40, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 48, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 72, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 96, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 144, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 160, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 192, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 200, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 320, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 384, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 576, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    // Grouped
    this->conv_params.push_back({2, 2, 2, 24, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 2, 2, 96, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 2, 2, 160, 64, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->Run();
}

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    if(argc == 1) {}
    else if(argc == 2)
    {
        param_mask = strtol(argv[1], nullptr, 0);
    }
    else
    {
        std::cout << "Usage of " << argv[0] << std::endl;
        std::cout << "Arg1: param_mask" << std::endl;
    }
    return RUN_ALL_TESTS();
}
