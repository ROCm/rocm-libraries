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
#include "ck/tensor_operation/gpu/device/convolution_backward_data_specialization.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/element/element_wise_operation.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_bwd_data_multiple_d_xdl_cshuffle_v3.hpp"

#include "ck/library/reference_tensor_operation/cpu/reference_conv_bwd_data.hpp"
#include "ck/library/utility/algorithm.hpp"
#include "ck/library/utility/check_err.hpp"
#include "ck/library/utility/convolution_parameter.hpp"
#include "ck/library/utility/convolution_host_tensor_descriptor_helper.hpp"
#include "ck/library/utility/device_memory.hpp"
#include "ck/library/utility/host_tensor.hpp"
#include "ck/library/utility/host_tensor_generator.hpp"

static ck::index_t param_mask = 0xffffff;

using AccDataType = float;
using Pass        = ck::tensor_operation::element_wise::PassThrough;

template <ck::index_t... Is>
using S = ck::Sequence<Is...>;

static constexpr auto ConvBwdDataDefault =
    ck::tensor_operation::device::ConvolutionBackwardDataSpecialization::Default;

// Device instances that load B with TDM. The last element of the tuple is the instance to run.
template <typename Tuple>
class TestGroupedConvndBwdDataTdm : public ::testing::Test
{
    protected:
    using DataType  = std::tuple_element_t<0, Tuple>;
    using OutLayout = std::tuple_element_t<1, Tuple>;
    using WeiLayout = std::tuple_element_t<2, Tuple>;
    using InLayout  = std::tuple_element_t<3, Tuple>;
    using Device    = std::tuple_element_t<4, Tuple>;

    std::vector<ck::utils::conv::ConvParam> conv_params;

    void SetUp() override
    {
        if(!ck::is_gfx125_supported())
        {
            GTEST_SKIP() << "TDM instances are only supported on gfx1250";
        }
    }

    template <ck::index_t NDimSpatial>
    bool RunCase(const ck::utils::conv::ConvParam& conv_param)
    {
        const auto out_g_n_k_wos_desc =
            ck::utils::conv::make_output_host_tensor_descriptor_g_n_k_wos_packed<OutLayout>(
                conv_param);

        const auto wei_g_k_c_xs_desc =
            ck::utils::conv::make_weight_host_tensor_descriptor_g_k_c_xs_packed<WeiLayout>(
                conv_param);

        const auto in_g_n_c_wis_desc =
            ck::utils::conv::make_input_host_tensor_descriptor_g_n_c_wis_packed<InLayout>(
                conv_param);

        ck::Tensor<DataType> out(out_g_n_k_wos_desc);
        ck::Tensor<DataType> wei(wei_g_k_c_xs_desc);
        ck::Tensor<DataType> in_host(in_g_n_c_wis_desc);
        ck::Tensor<DataType> in_device(in_g_n_c_wis_desc);

        // Small integer values keep every sum exact in the data type
        out.GenerateTensorValue(GeneratorTensor_2<DataType>{-1, 2});
        wei.GenerateTensorValue(GeneratorTensor_2<DataType>{-1, 2});

        ck::DeviceMem out_device_buf(sizeof(DataType) * out.mDesc.GetElementSpaceSize());
        ck::DeviceMem wei_device_buf(sizeof(DataType) * wei.mDesc.GetElementSpaceSize());
        ck::DeviceMem in_device_buf(sizeof(DataType) * in_device.mDesc.GetElementSpaceSize());
        out_device_buf.ToDevice(out.mData.data());
        wei_device_buf.ToDevice(wei.mData.data());
        in_device_buf.SetZero();

        std::array<ck::index_t, NDimSpatial + 3> out_lengths{};
        std::array<ck::index_t, NDimSpatial + 3> out_strides{};
        std::array<ck::index_t, NDimSpatial + 3> wei_lengths{};
        std::array<ck::index_t, NDimSpatial + 3> wei_strides{};
        std::array<ck::index_t, NDimSpatial + 3> in_lengths{};
        std::array<ck::index_t, NDimSpatial + 3> in_strides{};
        std::array<ck::index_t, NDimSpatial> conv_filter_strides{};
        std::array<ck::index_t, NDimSpatial> conv_filter_dilations{};
        std::array<ck::index_t, NDimSpatial> input_left_pads{};
        std::array<ck::index_t, NDimSpatial> input_right_pads{};

        auto copy = [](const auto& x, auto& y) { ck::ranges::copy(x, y.begin()); };

        copy(out_g_n_k_wos_desc.GetLengths(), out_lengths);
        copy(out_g_n_k_wos_desc.GetStrides(), out_strides);
        copy(wei_g_k_c_xs_desc.GetLengths(), wei_lengths);
        copy(wei_g_k_c_xs_desc.GetStrides(), wei_strides);
        copy(in_g_n_c_wis_desc.GetLengths(), in_lengths);
        copy(in_g_n_c_wis_desc.GetStrides(), in_strides);
        copy(conv_param.conv_filter_strides_, conv_filter_strides);
        copy(conv_param.conv_filter_dilations_, conv_filter_dilations);
        copy(conv_param.input_left_pads_, input_left_pads);
        copy(conv_param.input_right_pads_, input_right_pads);

        auto conv = Device{};

        auto argument = conv.MakeArgument(out_device_buf.GetDeviceBuffer(),
                                          wei_device_buf.GetDeviceBuffer(),
                                          std::array<const void*, 0>{},
                                          in_device_buf.GetDeviceBuffer(),
                                          out_lengths,
                                          out_strides,
                                          wei_lengths,
                                          wei_strides,
                                          {},
                                          {},
                                          in_lengths,
                                          in_strides,
                                          conv_filter_strides,
                                          conv_filter_dilations,
                                          input_left_pads,
                                          input_right_pads,
                                          Pass{},
                                          Pass{},
                                          Pass{},
                                          1);

        if(!conv.IsSupportedArgument(argument))
        {
            std::cout << conv.GetTypeString() << " does not support the case" << std::endl;
            return false;
        }

        conv.MakeInvoker().Run(argument, StreamConfig{nullptr, false});

        auto ref_conv = ck::tensor_operation::host::
            ReferenceConvBwdData<NDimSpatial, DataType, DataType, DataType, Pass, Pass, Pass>();

        auto ref_invoker = ref_conv.MakeInvoker();

        in_host.SetZero();

        auto ref_argument = ref_conv.MakeArgument(in_host,
                                                  wei,
                                                  out,
                                                  conv_param.conv_filter_strides_,
                                                  conv_param.conv_filter_dilations_,
                                                  conv_param.input_left_pads_,
                                                  conv_param.input_right_pads_,
                                                  Pass{},
                                                  Pass{},
                                                  Pass{});

        ref_invoker.Run(ref_argument);

        in_device_buf.FromDevice(in_device.mData.data());
        return ck::utils::check_err(in_device, in_host, conv.GetTypeString() + ": wrong result");
    }

    template <ck::index_t NDimSpatial>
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
            const bool success = RunCase<NDimSpatial>(param);
            pass               = pass && success;
            if(!success)
                std::cout << "Case " << param << " failed!" << std::endl;
        }
        EXPECT_TRUE(pass);
    }
};

using namespace ck::tensor_layout::convolution;

// The block tile is MPerBlock = 256 and the TDM tile of B is NPerBlock x KPerBlock.
// Load and math block sizes are 256.
template <ck::index_t NPerBlock,
          ck::index_t KPerBlock,
          ck::index_t MRepeat,
          ck::index_t NRepeat,
          typename AThreadCluster,
          typename CShuffleCluster>
using TdmDevice =
    ck::tensor_operation::device::DeviceGroupedConvBwdDataMultipleD_Wavelet_Xdl_CShuffleV3<
        2,
        NHWGK,
        GKYXC,
        ck::Tuple<>,
        NHWGC,
        ck::bhalf_t,
        ck::bhalf_t,
        AccDataType,
        ck::bhalf_t,
        ck::Tuple<>,
        ck::bhalf_t,
        Pass,
        Pass,
        Pass,
        ConvBwdDataDefault,
        true,
        true,
        256,
        256,
        256,
        NPerBlock,
        KPerBlock,
        8,
        8,
        16,
        16,
        MRepeat,
        NRepeat,
        AThreadCluster,
        S<1, 0, 2>,
        S<1, 0, 2>,
        2,
        8,
        8,
        1,
        S<2, 16, 8>,
        S<0, 2, 1>,
        S<0, 2, 1>,
        1,
        8,
        8,
        1,
        1,
        1,
        CShuffleCluster,
        8,
        ck::bhalf_t,
        ck::bhalf_t,
        true>;

// clang-format off
using KernelTypes2d = ::testing::Types<
    // NPerBlock is a power of two
    std::tuple<ck::bhalf_t, NHWGK, GKYXC, NHWGC, TdmDevice<128, 128, 8, 4, S<16, 16, 1>, S<1, 32, 1, 8>>>,
    // NPerBlock is not a power of two
    std::tuple<ck::bhalf_t, NHWGK, GKYXC, NHWGC, TdmDevice<160, 128, 4, 5, S<16, 16, 1>, S<1, 64, 1, 4>>>,
    std::tuple<ck::bhalf_t, NHWGK, GKYXC, NHWGC, TdmDevice<192, 128, 8, 3, S<16, 16, 1>, S<1, 32, 1, 8>>>,
    std::tuple<ck::bhalf_t, NHWGK, GKYXC, NHWGC, TdmDevice<192,  64, 8, 3, S< 8, 32, 1>, S<1, 32, 1, 8>>>,
    std::tuple<ck::bhalf_t, NHWGK, GKYXC, NHWGC, TdmDevice<192,  96, 8, 3, S< 4, 64, 1>, S<1, 32, 1, 8>>>>;
// clang-format on

template <typename Tuple>
class TestGroupedConvndBwdDataTdm2d : public TestGroupedConvndBwdDataTdm<Tuple>
{
};

TYPED_TEST_SUITE(TestGroupedConvndBwdDataTdm2d, KernelTypes2d);

TYPED_TEST(TestGroupedConvndBwdDataTdm2d, Test2D)
{
    this->conv_params.clear();

    // C (the GEMM N dimension) is not a power of two and is smaller than, equal to, between and
    // larger than NPerBlock
    this->conv_params.push_back({2, 1, 2, 64, 24, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 40, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 48, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 72, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 96, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 144, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 160, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 192, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 200, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 320, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 384, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 1, 2, 64, 576, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    // Grouped
    this->conv_params.push_back({2, 2, 2, 64, 24, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 2, 2, 64, 96, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->conv_params.push_back({2, 2, 2, 64, 160, {3, 3}, {8, 8}, {1, 1}, {1, 1}, {1, 1}, {1, 1}});
    this->template Run<2>();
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
