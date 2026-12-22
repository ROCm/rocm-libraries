/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include "framework/backend_param.hpp"
#include "framework/skip_list.hpp"

using namespace rpptest;

// A null handle or descriptor is reported as a status, not an exception or a crash.
class NullArgumentTest : public SkipListTest<RppBackend> {
   protected:
    void SetUp() override {
        SkipListTest<RppBackend>::SetUp();
        ASSERT_EQ(rppCreate(&handle, 1, 0, nullptr, GetParam()), rppStatusSuccess);
        generic.numDims = 2;
        generic.offsetInBytes = 0;
        generic.dataType = RpptDataType::F32;
        generic.layout = RpptLayout::NHWC;
        generic.dims[0] = 1;
        generic.dims[1] = 8;
        generic.strides[0] = 8;
        generic.strides[1] = 1;
    }
    void TearDown() override { EXPECT_EQ(rppDestroy(handle, GetParam()), rppStatusSuccess); }

    RppStatus flip(RpptDescPtr src, RpptDescPtr dst, rppHandle_t h) {
        return rppt_flip(nullptr, src, nullptr, dst, nullptr, nullptr, nullptr, RpptRoiType::XYWH,
                         h, GetParam());
    }
    RppStatus log(RpptGenericDescPtr src, RpptGenericDescPtr dst, rppHandle_t h) {
        return rppt_log(nullptr, src, nullptr, dst, nullptr, h, GetParam());
    }

    rppHandle_t handle = nullptr;
    RpptDesc image{1, 3, 8, 8, RpptDataType::U8, RpptLayout::NHWC};
    RpptGenericDesc generic{};
};

TEST_P(NullArgumentTest, Handle) {
    EXPECT_EQ(flip(&image, &image, nullptr), RPP_ERROR_INVALID_ARGUMENTS);
    EXPECT_EQ(log(&generic, &generic, nullptr), RPP_ERROR_INVALID_ARGUMENTS);
}

TEST_P(NullArgumentTest, ImageDescriptor) {
    EXPECT_EQ(flip(nullptr, &image, handle), RPP_ERROR_INVALID_ARGUMENTS);
    EXPECT_EQ(flip(&image, nullptr, handle), RPP_ERROR_INVALID_ARGUMENTS);
}

TEST_P(NullArgumentTest, GenericDescriptor) {
    EXPECT_EQ(log(nullptr, &generic, handle), RPP_ERROR_INVALID_ARGUMENTS);
    EXPECT_EQ(log(&generic, nullptr, handle), RPP_ERROR_INVALID_ARGUMENTS);
}

INSTANTIATE_TEST_SUITE_P(, NullArgumentTest, ::testing::ValuesIn(available_backends()),
                         [](const ::testing::TestParamInfo<RppBackend>& info) {
                             return backend_name(info.param);
                         });
