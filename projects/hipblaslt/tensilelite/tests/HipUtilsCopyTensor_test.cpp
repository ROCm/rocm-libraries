// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "DeviceTestUtils.hpp"
#include <Tensile/TensorDescriptor.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <memory>

TEST(HipUtilsCopyTensor, CopiesContiguousSource)
{
    SKIP_IF_NO_DEVICE();
    std::array<int32_t, 12> const src{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::array<int32_t, 12>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {3, 2, 2});
    TensileLite::hip::CopyTensorVoid(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, src);
}

TEST(HipUtilsCopyTensor, CopiesPaddedSourceWithoutChangingPadding)
{
    SKIP_IF_NO_DEVICE();
    // Include trailing padding so an over-wide copy is visible in the comparison.
    std::array<int32_t, 26> const src{1, 2, 3, 99, 99, 4,  5,  6,  99, 99, 99, 99, 99,
                                      7, 8, 9, 99, 99, 10, 11, 12, 99, 99, 99, 99, 99};
    std::array<int32_t, 26> const expected{1, 2, 3, -1, -1, 4,  5,  6,  -1, -1, -1, -1, -1,
                                           7, 8, 9, -1, -1, 10, 11, 12, -1, -1, -1, -1, -1};
    std::array<int32_t, 26>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc(
        "copy", rocisa::DataType::Int32, {3, 2, 2}, {1, 5, 13});
    TensileLite::hip::CopyTensorVoid(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, expected);
}

TEST(HipUtilsCopyTensor, TypedCopyRepeatsAZeroStrideDimension)
{
    SKIP_IF_NO_DEVICE();
    // A 4-element bias shared by 3 batches. Coalescing the batch dimension would copy
    // 3 elements instead of 4; the last element of dst is a canary.
    std::array<int32_t, 4> const src{1, 2, 3, 4};
    std::array<int32_t, 5>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {4, 3}, {1, 0});
    TensileLite::hip::CopyTensor(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, (std::array<int32_t, 5>{1, 2, 3, 4, -1}));
}

TEST(HipUtilsCopyTensor, TypedCopyDoesNotReadPastAZeroStrideTensor)
{
    SKIP_IF_NO_DEVICE();
    // A 2-element tensor shared by 5 batches. Coalescing the batch dimension would copy
    // 5 elements; the elements of src past the tensor are never copied.
    std::array<int32_t, 6> const src{1, 2, 77, 77, 77, 77};
    std::array<int32_t, 6>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {2, 5}, {1, 0});
    TensileLite::hip::CopyTensor(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, (std::array<int32_t, 6>{1, 2, -1, -1, -1, -1}));
}

TEST(HipUtilsCopyTensor, VoidCopyRepeatsAZeroStrideDimension)
{
    SKIP_IF_NO_DEVICE();
    // TypedCopyRepeatsAZeroStrideDimension through CopyTensorVoid.
    std::array<int32_t, 4> const src{1, 2, 3, 4};
    std::array<int32_t, 5>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {4, 3}, {1, 0});
    TensileLite::hip::CopyTensorVoid(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, (std::array<int32_t, 5>{1, 2, 3, 4, -1}));
}

TEST(HipUtilsCopyTensor, VoidCopyDoesNotReadPastAZeroStrideTensor)
{
    SKIP_IF_NO_DEVICE();
    // TypedCopyDoesNotReadPastAZeroStrideTensor through CopyTensorVoid.
    std::array<int32_t, 6> const src{1, 2, 77, 77, 77, 77};
    std::array<int32_t, 6>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {2, 5}, {1, 0});
    TensileLite::hip::CopyTensorVoid(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, (std::array<int32_t, 6>{1, 2, -1, -1, -1, -1}));
}

TEST(HipUtilsCopyTensor, TypedCopyOfAZeroStrideFirstDimensionCopiesOneElement)
{
    SKIP_IF_NO_DEVICE();
    // One element shared by every coordinate of the only dimension. Coalescing that
    // dimension would copy zero bytes.
    std::array<int32_t, 4> const src{7, 77, 77, 77};
    std::array<int32_t, 4>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {4}, {0});
    TensileLite::hip::CopyTensor(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, (std::array<int32_t, 4>{7, -1, -1, -1}));
}

TEST(HipUtilsCopyTensor, TypedCopyOfAZeroStrideFirstDimensionKeepsTheOtherStrides)
{
    SKIP_IF_NO_DEVICE();
    // Element (i, j) is at 4 * j, so only the first of every 4 elements is read.
    // Coalescing the zero-stride first dimension would copy zero bytes.
    std::array<int32_t, 8> const src{1, 77, 77, 77, 5, 77, 77, 77};
    std::array<int32_t, 8>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {4, 2}, {0, 4});
    TensileLite::hip::CopyTensor(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, (std::array<int32_t, 8>{1, -1, -1, -1, 5, -1, -1, -1}));
}

TEST(HipUtilsCopyTensor, VoidCopyOfAZeroStrideFirstDimensionCopiesOneElement)
{
    SKIP_IF_NO_DEVICE();
    // One element shared by every coordinate of the only dimension. Coalescing that
    // dimension would copy zero bytes.
    std::array<int32_t, 4> const src{7, 77, 77, 77};
    std::array<int32_t, 4>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {4}, {0});
    TensileLite::hip::CopyTensorVoid(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, (std::array<int32_t, 4>{7, -1, -1, -1}));
}

TEST(HipUtilsCopyTensor, VoidCopyOfAZeroStrideFirstDimensionKeepsTheOtherStrides)
{
    SKIP_IF_NO_DEVICE();
    // Element (i, j) is at 4 * j, so only the first of every 4 elements is read.
    // Coalescing the zero-stride first dimension would copy zero bytes.
    std::array<int32_t, 8> const src{1, 77, 77, 77, 5, 77, 77, 77};
    std::array<int32_t, 8>       dst;
    dst.fill(-1);

    TensileLite::TensorDescriptor const desc("copy", rocisa::DataType::Int32, {4, 2}, {0, 4});
    TensileLite::hip::CopyTensorVoid(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);

    EXPECT_EQ(dst, (std::array<int32_t, 8>{1, -1, -1, -1, 5, -1, -1, -1}));
}

TEST(HipUtilsCopyTensor, CopiesTheUnionOfOverlappingRows)
{
    std::array<int32_t, 7> const        src{1, 2, 3, 4, 5, 6, 99};
    std::array<int32_t, 7> const        expected{1, 2, 3, 4, 5, 6, -1};
    TensileLite::TensorDescriptor const desc("overlap", rocisa::DataType::Int32, {4, 2}, {1, 2});
    std::array<int32_t, 7>              dst;
    dst.fill(-1);
    TensileLite::hip::CopyTensorVoid(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
    EXPECT_EQ(dst, expected);

    dst.fill(-1);
    TensileLite::hip::CopyTensor(dst.data(), src.data(), desc, hipMemcpyHostToHost);
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
    EXPECT_EQ(dst, expected);
}

TEST(HipUtilsCopyTensor, PackedTransfersPreserveNeighboringNibblesOnTheRequestedStream)
{
    if(TensileLite::DataTypeInfo::Get(rocisa::DataType::Float4).elementSize != 0.5f)
        GTEST_SKIP() << "requires packed FP4 storage";
    int devices = 0;
    if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
        GTEST_SKIP() << "requires a HIP device";

    // The four coordinates occupy nibbles 0, 3, 5 and 8.
    TensileLite::TensorDescriptor const desc("nibbles", rocisa::DataType::Float4, {2, 2}, {3, 5});
    std::array<uint8_t, 5> const        src{0x12, 0x34, 0x56, 0x78, 0x9a};
    std::array<uint8_t, 5> const        initial{0xab, 0xcd, 0xef, 0x01, 0x23};
    std::array<uint8_t, 5> const        expected{0xa2, 0x3d, 0x5f, 0x01, 0x2a};

    hipStream_t stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    std::unique_ptr<std::remove_pointer_t<hipStream_t>, decltype(&hipStreamDestroy)> ownedStream(
        stream, hipStreamDestroy);
    void* device;
    ASSERT_EQ(hipMalloc(&device, src.size()), hipSuccess);
    std::unique_ptr<void, decltype(&hipFree)> allocation(device, hipFree);

    for(auto direction : {hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDefault})
    {
        SCOPED_TRACE(direction);
        auto        actual = initial;
        bool const  toHost = direction == hipMemcpyDeviceToHost;
        auto const& upload = toHost ? src : initial;
        ASSERT_EQ(
            hipMemcpyAsync(device, upload.data(), upload.size(), hipMemcpyHostToDevice, stream),
            hipSuccess);
        TensileLite::hip::CopyTensorVoid(
            toHost ? actual.data() : device, toHost ? device : src.data(), desc, direction, stream);
        if(!toHost)
            ASSERT_EQ(
                hipMemcpyAsync(actual.data(), device, actual.size(), hipMemcpyDeviceToHost, stream),
                hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        EXPECT_EQ(actual, expected);
    }
}
