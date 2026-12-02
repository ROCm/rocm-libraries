// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Allocators.hpp>
#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn-gpu-ref/GpuReferenceValidationFactory.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_gpu_ref;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

namespace
{

// ============================================================================
// Floating-point validation tests
// ============================================================================

template <typename T>
class TestGpuFpValidation : public ::testing::Test
{
};

using FpTypes = ::testing::Types<float, HalfType, BFloat16Type, double>;
TYPED_TEST_SUITE(TestGpuFpValidation, FpTypes, );

TYPED_TEST(TestGpuFpValidation, ExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({2, 3, 4});
    Tensor<TypeParam> impl({2, 3, 4});

    fillWithRandomValues(ref, static_cast<TypeParam>(-1.0f), static_cast<TypeParam>(1.0f), 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    ref.memory().hostData();

    // Copy ref data into impl so they are identical
    const auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        implHost[i] = refHost[i];
    }

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, WithinTolerancePasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4, 4});
    Tensor<TypeParam> impl({4, 4});

    fillWithRandomValues(ref, static_cast<TypeParam>(-1.0f), static_cast<TypeParam>(1.0f), 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    ref.memory().hostData();

    const auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        // Add small perturbation within tolerance
        implHost[i] = static_cast<TypeParam>(static_cast<float>(refHost[i]) + 1e-6f);
    }

    const float tolerance = 1e-4f;
    const GpuFpReferenceValidation<TypeParam> validator(tolerance, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, BeyondToleranceFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4, 4});
    Tensor<TypeParam> impl({4, 4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(2.0f);
    }

    const float tolerance = 1e-6f;
    const GpuFpReferenceValidation<TypeParam> validator(tolerance, 0.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, NaNFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(1.0f);
    }

    // Set one element to NaN in the implementation
    implHost[0] = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, NaNInReferenceFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(1.0f);
    }

    // Set one element to NaN in the reference
    refHost[0] = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, InfFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(1.0f);
    }

    // Set one element to Inf in the reference
    refHost[0] = static_cast<TypeParam>(std::numeric_limits<float>::infinity());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, InfInImplementationFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(1.0f);
    }

    // Set one element to Inf in the implementation
    implHost[0] = static_cast<TypeParam>(std::numeric_limits<float>::infinity());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, SingleElementExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({1});
    Tensor<TypeParam> impl({1});

    ref.memory().hostData()[0] = static_cast<TypeParam>(1.0f);
    impl.memory().hostData()[0] = static_cast<TypeParam>(1.0f);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, DimensionMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({2, 3});
    Tensor<TypeParam> impl({3, 2});

    const GpuFpReferenceValidation<TypeParam> validator;
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, EmptyTensorsPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref(std::vector<int64_t>{});
    Tensor<TypeParam> impl(std::vector<int64_t>{});

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, RelativeToleranceWorks)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();

    // Large values with small relative difference
    refHost[0] = static_cast<TypeParam>(100.0f);
    implHost[0] = static_cast<TypeParam>(100.05f);

    refHost[1] = static_cast<TypeParam>(100.0f);
    implHost[1] = static_cast<TypeParam>(100.05f);

    refHost[2] = static_cast<TypeParam>(100.0f);
    implHost[2] = static_cast<TypeParam>(100.05f);

    refHost[3] = static_cast<TypeParam>(100.0f);
    implHost[3] = static_cast<TypeParam>(100.05f);

    // rtol=0.001 gives threshold = 0.0 + 0.001 * 100.0 = 0.1 > 0.05 => pass
    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.001f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// ============================================================================
// Integer validation tests
// ============================================================================

template <typename T>
class TestGpuIntValidation : public ::testing::Test
{
};

using IntTypes = ::testing::Types<int8_t, uint8_t, int32_t>;
TYPED_TEST_SUITE(TestGpuIntValidation, IntTypes, );

TYPED_TEST(TestGpuIntValidation, ExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({2, 3, 4});
    Tensor<TypeParam> impl({2, 3, 4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(i % 10);
        implHost[i] = static_cast<TypeParam>(i % 10);
    }

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntValidation, MismatchFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1);
        implHost[i] = static_cast<TypeParam>(1);
    }

    // Introduce a single mismatch
    implHost[2] = static_cast<TypeParam>(2);

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntValidation, SingleElementExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({1});
    Tensor<TypeParam> impl({1});

    ref.memory().hostData()[0] = static_cast<TypeParam>(5);
    impl.memory().hostData()[0] = static_cast<TypeParam>(5);

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntValidation, DimensionMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({2, 3});
    Tensor<TypeParam> impl({3, 2});

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntValidation, EmptyTensorsPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref(std::vector<int64_t>{});
    Tensor<TypeParam> impl(std::vector<int64_t>{});

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// Tensor::fillWithSentinelValue() leaves the type's maximum in an unwritten integer
// output. If neither the engine nor the reference wrote an element, both sides hold it
// and are equal, and the comparison must still fail, as CpuIntReferenceValidation does.
TYPED_TEST(TestGpuIntValidation, SentinelValueFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});
    ref.fillWithValue(static_cast<TypeParam>(1));
    impl.fillWithValue(static_cast<TypeParam>(1));
    ref.memory().hostData()[2] = std::numeric_limits<TypeParam>::max();
    impl.memory().hostData()[2] = std::numeric_limits<TypeParam>::max();

    const GpuIntReferenceValidation<TypeParam> gpu;
    const CpuIntReferenceValidation<TypeParam> cpu;
    EXPECT_FALSE(gpu.allClose(ref, impl));
    EXPECT_FALSE(cpu.allClose(ref, impl));
}

// ============================================================================
// Factory function tests
// ============================================================================

TEST(TestGpuValidatorFactory, CreatesFloatValidator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::FLOAT);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesHalfValidator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::HALF);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesBfloat16Validator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::BFLOAT16);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesDoubleValidator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::DOUBLE);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesInt8Validator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::INT8);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesUint8Validator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::UINT8);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesInt32Validator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::INT32);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, FloatValidatorPassesMatchingData)
{
    SKIP_IF_NO_DEVICES();

    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::FLOAT, 0.0f, 0.0f);
    ASSERT_NE(validator, nullptr);

    Tensor<float> ref({4});
    Tensor<float> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<float>(i);
        implHost[i] = static_cast<float>(i);
    }

    ASSERT_TRUE(validator->allClose(ref, impl));

    // Introduce a mismatch to confirm the validator actually checks values
    implHost[0] = 999.0f;
    impl.markHostModified();
    ASSERT_FALSE(validator->allClose(ref, impl));
}

TEST(TestGpuValidatorFactory, Int32ValidatorPassesMatchingData)
{
    SKIP_IF_NO_DEVICES();

    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::INT32);
    ASSERT_NE(validator, nullptr);

    Tensor<int32_t> ref({4});
    Tensor<int32_t> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<int32_t>(i);
        implHost[i] = static_cast<int32_t>(i);
    }

    ASSERT_TRUE(validator->allClose(ref, impl));

    // Introduce a mismatch to confirm the validator actually checks values
    implHost[0] = 999;
    impl.markHostModified();
    ASSERT_FALSE(validator->allClose(ref, impl));
}

TEST(TestGpuValidatorFactory, ThrowsOnUnsupportedType)
{
    ASSERT_THROW(createGpuAllCloseValidator(hipdnn_frontend::DataType::FP8_E4M3),
                 std::runtime_error);
}

TEST(TestGpuValidatorFactory, TemplatedCreatesFloat)
{
    const auto validator = createGpuAllCloseValidator<float>();
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, TemplatedCreatesInt32)
{
    const auto validator = createGpuAllCloseValidator<int32_t>();
    ASSERT_NE(validator, nullptr);
}

// ============================================================================
// Ragged (RFC 0014) validation tests
// ============================================================================

// Logical [B, H, S, D] = [2, 2, 3, 2] in the BSHD physical layout (sequence stride 4).
const std::vector<int64_t> K_RAGGED_DIMS = {2, 2, 3, 2};
const std::vector<int64_t> K_RAGGED_STRIDES = {12, 2, 4, 1};
// Batch 0 stores 2 sequence rows and batch 1 stores 3, so batch 0's third row is out of block.
const std::vector<int32_t> K_RAGGED_OFFSETS = {0, 8, 20};
// Batch 0 stores all 3 sequence rows and batch 1 stores 2, so the out-of-block third row of
// the last batch lies past the end of the 20-element buffer instead of aliasing another
// batch's rows.
const std::vector<int32_t> K_SHORT_LAST_BATCH_OFFSETS = {0, 12, 20};

// One sequence row of K_RAGGED_DIMS in the K_RAGGED_STRIDES layout (the sequence stride).
constexpr size_t K_TAIL_ELEMENTS = 4;

// Device allocator that over-allocates by one sequence row and sets every byte of the
// allocation to FillByte. The tensor copies only its stored elements to the device, so the
// slack past them keeps FillByte, and a kernel that reads past the stored elements sees a
// value the test chose instead of whatever the allocation happened to hold.
template <typename T, unsigned char FillByte>
class TailFilledDeviceAllocator : public IDeviceAllocator<T>
{
public:
    [[nodiscard]] T* allocate(std::size_t n) override
    {
        const size_t bytes = (n + K_TAIL_ELEMENTS) * sizeof(T);
        void* ptr = nullptr;
        if(hipMalloc(&ptr, bytes) != hipSuccess)
        {
            throw std::bad_alloc();
        }
        // Synchronize so the fill cannot land after the tensor's host-to-device copy, which
        // may run on another stream.
        if(hipMemset(ptr, FillByte, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess)
        {
            std::ignore = hipFree(ptr);
            throw std::bad_alloc();
        }
        return static_cast<T*>(ptr);
    }

    void deallocate(T* p, [[maybe_unused]] std::size_t n) noexcept override
    {
        std::ignore = hipFree(p);
    }
};

// Batch 0's offsets span 3 sequence rows but its seq_len is 2, so its third row (elements
// 8..11) is a gap: physical storage that belongs to no batch.
const std::vector<int32_t> K_GAPPED_OFFSETS = {0, 12, 24};
const std::vector<int32_t> K_GAPPED_SEQ_LENS = {2, 3};
constexpr size_t K_GAP_BEGIN = 8;
constexpr size_t K_GAP_END = 12;

std::shared_ptr<Tensor<int32_t>> makeIndexTensor(const std::vector<int32_t>& values)
{
    auto tensor = std::make_shared<Tensor<int32_t>>(
        std::vector<int64_t>{static_cast<int64_t>(values.size()), 1, 1, 1});
    for(size_t i = 0; i < values.size(); ++i)
    {
        tensor->setHostValue(values[i], static_cast<int64_t>(i), 0, 0, 0);
    }
    return tensor;
}

template <typename T, typename DeviceAlloc = DeviceAllocator<T>>
RaggedTensor<T, HostAllocator<T>, DeviceAlloc>
    makeRaggedTensor(const std::vector<int32_t>& offsets = K_RAGGED_OFFSETS,
                     const std::vector<int64_t>& strides = K_RAGGED_STRIDES,
                     const std::vector<int32_t>& seqLens = {})
{
    return RaggedTensor<T, HostAllocator<T>, DeviceAlloc>(
        K_RAGGED_DIMS,
        strides,
        SDPA_SEQ_AXIS,
        makeIndexTensor(offsets),
        std::nullopt,
        1,
        seqLens.empty() ? nullptr : makeIndexTensor(seqLens));
}

// Writes value(i) to the i-th stored element. A ragged buffer is packed by batch, so every
// stored element is an in-block logical position.
template <typename T, typename ValueFn>
void fillStored(RaggedTensorBase<T>& tensor, ValueFn value)
{
    auto* host = tensor.memory().hostData();
    for(size_t i = 0; i < tensor.elementCount(); ++i)
    {
        host[i] = static_cast<T>(value(i));
    }
}

template <typename T>
class TestGpuFpRaggedValidation : public ::testing::Test
{
};

TYPED_TEST_SUITE(TestGpuFpRaggedValidation, FpTypes, );

TYPED_TEST(TestGpuFpRaggedValidation, MatchPasses)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>();
    fillStored(ref, [](size_t i) { return static_cast<float>(i) * 0.25f; });
    fillStored(impl, [](size_t i) { return static_cast<float>(i) * 0.25f; });

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(ref, impl));
}

// The last stored element belongs to the last row of the last batch, so the kernel must
// base batch 1 at its row offset to reach it.
TYPED_TEST(TestGpuFpRaggedValidation, MismatchInLastBatchFails)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>();
    fillStored(ref, [](size_t) { return 1.0f; });
    fillStored(impl, [](size_t) { return 1.0f; });
    impl.memory().hostData()[impl.elementCount() - 1] = static_cast<TypeParam>(2.0f);

    const GpuFpReferenceValidation<TypeParam> validator(1e-3f, 0.0f);
    EXPECT_FALSE(validator.allClose(ref, impl));
}

// A ragged reference marks the positions it leaves undefined with NaN; whatever the
// implementation wrote there is not graded.
TYPED_TEST(TestGpuFpRaggedValidation, NaNInReferenceIsSkipped)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>();
    fillStored(ref, [](size_t) { return 1.0f; });
    fillStored(impl, [](size_t) { return 1.0f; });
    ref(1, 1, 2, 1) = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());
    impl(1, 1, 2, 1) = static_cast<TypeParam>(123.0f);

    const GpuFpReferenceValidation<TypeParam> gpu(0.0f, 0.0f);
    const CpuFpReferenceValidation<TypeParam> cpu(0.0f, 0.0f);
    EXPECT_TRUE(gpu.allClose(ref, impl));
    EXPECT_TRUE(cpu.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpRaggedValidation, NaNInImplementationFails)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>();
    fillStored(ref, [](size_t) { return 1.0f; });
    fillStored(impl, [](size_t) { return 1.0f; });
    impl(0, 1, 1, 0) = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    EXPECT_FALSE(validator.allClose(ref, impl));
}

// Nothing graded is not a pass.
TYPED_TEST(TestGpuFpRaggedValidation, AllNaNReferenceFails)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>();
    fillStored(ref, [](size_t) { return std::numeric_limits<float>::quiet_NaN(); });
    fillStored(impl, [](size_t) { return 1.0f; });

    const GpuFpReferenceValidation<TypeParam> gpu(1.0f, 1.0f);
    const CpuFpReferenceValidation<TypeParam> cpu(1.0f, 1.0f);
    EXPECT_FALSE(gpu.allClose(ref, impl));
    EXPECT_FALSE(cpu.allClose(ref, impl));
}

// A batch with no stored rows has every logical position out of block.
TYPED_TEST(TestGpuFpRaggedValidation, EmptyBatchPasses)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>({0, 0, 12});
    auto impl = makeRaggedTensor<TypeParam>({0, 0, 12});
    fillStored(ref, [](size_t i) { return static_cast<float>(i); });
    fillStored(impl, [](size_t i) { return static_cast<float>(i); });

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(ref, impl));
}

// With a short last batch, an out-of-block position has no batch after it to alias: reading
// it would run past the stored elements. The slack there holds 0 in the reference and a
// nonzero value in the implementation, so the comparison passes only if those positions are
// skipped rather than read.
TYPED_TEST(TestGpuFpRaggedValidation, ShortLastBatchDoesNotReadPastBuffer)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam, TailFilledDeviceAllocator<TypeParam, 0x00>>(
        K_SHORT_LAST_BATCH_OFFSETS);
    auto impl = makeRaggedTensor<TypeParam, TailFilledDeviceAllocator<TypeParam, 0x40>>(
        K_SHORT_LAST_BATCH_OFFSETS);
    fillStored(ref, [](size_t i) { return static_cast<float>(i) * 0.25f; });
    fillStored(impl, [](size_t i) { return static_cast<float>(i) * 0.25f; });

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(ref, impl));
}

// With seq_len, a batch can own fewer rows than its offsets span. The gap rows hold
// different values in the two tensors, so the comparison passes only if each batch is cut
// at its length rather than at the next batch's offset. A live row that differs still fails.
TYPED_TEST(TestGpuFpRaggedValidation, GappedLayoutSkipsRowsPastEachLength)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>(K_GAPPED_OFFSETS, K_RAGGED_STRIDES, K_GAPPED_SEQ_LENS);
    auto impl = makeRaggedTensor<TypeParam>(K_GAPPED_OFFSETS, K_RAGGED_STRIDES, K_GAPPED_SEQ_LENS);
    ASSERT_EQ(ref.raggedIterationInfo()->seqExtent(0), 2);

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementSpace(); ++i)
    {
        const bool inGap = i >= K_GAP_BEGIN && i < K_GAP_END;
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(inGap ? 99.0f : 1.0f);
    }

    const GpuFpReferenceValidation<TypeParam> gpu(0.0f, 0.0f);
    const CpuFpReferenceValidation<TypeParam> cpu(0.0f, 0.0f);
    EXPECT_TRUE(gpu.allClose(ref, impl));
    EXPECT_TRUE(cpu.allClose(ref, impl));

    impl(0, 1, 1, 1) = static_cast<TypeParam>(2.0f);
    impl.markHostModified();
    EXPECT_FALSE(gpu.allClose(ref, impl));
    EXPECT_FALSE(cpu.allClose(ref, impl));
}

// Same ragged layout (origins, lengths and sequence stride) but H and D strides swapped: the
// kernel must pair elements by logical index, not by stored position.
TYPED_TEST(TestGpuFpRaggedValidation, DifferentInnerStridesCompareLogically)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>(K_RAGGED_OFFSETS, {12, 1, 4, 2});
    ASSERT_EQ(ref.raggedIterationInfo(), impl.raggedIterationInfo());

    const auto layout = ref.raggedIterationInfo();
    float next = 0.0f;
    for(int64_t b = 0; b < K_RAGGED_DIMS[0]; ++b)
    {
        for(int64_t h = 0; h < K_RAGGED_DIMS[1]; ++h)
        {
            for(int64_t s = 0; s < layout->seqExtent(b); ++s)
            {
                for(int64_t d = 0; d < K_RAGGED_DIMS[3]; ++d)
                {
                    ref(b, h, s, d) = static_cast<TypeParam>(next);
                    impl(b, h, s, d) = static_cast<TypeParam>(next);
                    next += 1.0f;
                }
            }
        }
    }

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpRaggedValidation, DifferentRaggedLayoutsFail)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>({0, 12, 20});
    fillStored(ref, [](size_t) { return 1.0f; });
    fillStored(impl, [](size_t) { return 1.0f; });

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    EXPECT_FALSE(validator.allClose(ref, impl));
}

TEST(TestGpuValidationRagged, RaggedAgainstDenseFails)
{
    SKIP_IF_NO_DEVICES();

    auto ragged = makeRaggedTensor<float>();
    Tensor<float> dense(K_RAGGED_DIMS, K_RAGGED_STRIDES);

    const GpuFpReferenceValidation<float> validator(1.0f, 1.0f);
    EXPECT_FALSE(validator.allClose(dense, ragged));
    EXPECT_FALSE(validator.allClose(ragged, dense));
}

TYPED_TEST(TestGpuFpRaggedValidation, AgreesWithCpuOnPassAndFail)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>();
    fillStored(ref, [](size_t i) { return static_cast<float>(i) * 0.01f; });
    fillStored(impl, [](size_t i) { return static_cast<float>(i) * 0.01f + 1e-7f; });
    ref(0, 0, 1, 1) = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());

    const GpuFpReferenceValidation<TypeParam> gpu(1e-4f, 0.0f);
    const CpuFpReferenceValidation<TypeParam> cpu(1e-4f, 0.0f);
    EXPECT_TRUE(gpu.allClose(ref, impl));
    EXPECT_TRUE(cpu.allClose(ref, impl));

    impl(1, 0, 2, 0) = static_cast<TypeParam>(5.0f);
    impl.markHostModified();
    EXPECT_FALSE(gpu.allClose(ref, impl));
    EXPECT_FALSE(cpu.allClose(ref, impl));
}

template <typename T>
class TestGpuIntRaggedValidation : public ::testing::Test
{
};

TYPED_TEST_SUITE(TestGpuIntRaggedValidation, IntTypes, );

TYPED_TEST(TestGpuIntRaggedValidation, MatchPassesAndMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>();
    fillStored(ref, [](size_t i) { return i % 10; });
    fillStored(impl, [](size_t i) { return i % 10; });

    const GpuIntReferenceValidation<TypeParam> validator;
    EXPECT_TRUE(validator.allClose(ref, impl));

    impl.memory().hostData()[impl.elementCount() - 1] = static_cast<TypeParam>(42);
    impl.markHostModified();
    EXPECT_FALSE(validator.allClose(ref, impl));
}

// Integer counterpart of ShortLastBatchDoesNotReadPastBuffer for validateExact.
TYPED_TEST(TestGpuIntRaggedValidation, ShortLastBatchDoesNotReadPastBuffer)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam, TailFilledDeviceAllocator<TypeParam, 0x00>>(
        K_SHORT_LAST_BATCH_OFFSETS);
    auto impl = makeRaggedTensor<TypeParam, TailFilledDeviceAllocator<TypeParam, 0x40>>(
        K_SHORT_LAST_BATCH_OFFSETS);
    fillStored(ref, [](size_t i) { return i % 10; });
    fillStored(impl, [](size_t i) { return i % 10; });

    const GpuIntReferenceValidation<TypeParam> validator;
    EXPECT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntRaggedValidation, DifferentRaggedLayoutsFail)
{
    SKIP_IF_NO_DEVICES();

    auto ref = makeRaggedTensor<TypeParam>();
    auto impl = makeRaggedTensor<TypeParam>({0, 12, 20});
    fillStored(ref, [](size_t) { return 1; });
    fillStored(impl, [](size_t) { return 1; });

    const GpuIntReferenceValidation<TypeParam> validator;
    EXPECT_FALSE(validator.allClose(ref, impl));
}

template <typename T>
void expectRaggedRejected(const IReferenceValidation& validator)
{
    auto reference = makeRaggedTensor<T>();
    auto implementation = makeRaggedTensor<T>();
    EXPECT_THROW(validator.allClose(reference, implementation), std::invalid_argument);

    Tensor<T> dense(K_RAGGED_DIMS, K_RAGGED_STRIDES);
    EXPECT_THROW(validator.allClose(dense, implementation), std::invalid_argument);
}

TEST(TestGpuValidationRaggedRejection, RmsValidatorThrowsOnRaggedTensors)
{
    const auto validator = createGpuRmsValidator(hipdnn_frontend::DataType::FLOAT, 1e-5f);
    ASSERT_NE(validator, nullptr);
    expectRaggedRejected<float>(*validator);
}

// ============================================================================
// Constructor validation tests
// ============================================================================

TEST(TestGpuFpValidationConstruction, NegativeAbsoluteToleranceThrows)
{
    ASSERT_THROW(GpuFpReferenceValidation<float>(-1.0f, 0.0f), std::invalid_argument);
}

TEST(TestGpuFpValidationConstruction, NegativeRelativeToleranceThrows)
{
    ASSERT_THROW(GpuFpReferenceValidation<float>(0.0f, -1.0f), std::invalid_argument);
}

TEST(TestGpuFpValidationConstruction, NaNToleranceThrows)
{
    ASSERT_THROW(GpuFpReferenceValidation<float>(std::numeric_limits<float>::quiet_NaN(), 0.0f),
                 std::invalid_argument);
}

TEST(TestGpuFpValidationConstruction, InfToleranceThrows)
{
    ASSERT_THROW(GpuFpReferenceValidation<float>(std::numeric_limits<float>::infinity(), 0.0f),
                 std::invalid_argument);
}

// ============================================================================
// GPU vs CPU consistency tests
// ============================================================================

template <typename T>
class TestGpuVsCpuValidation : public ::testing::Test
{
};

using GpuCpuFpTypes = ::testing::Types<float, HalfType, BFloat16Type, double>;
TYPED_TEST_SUITE(TestGpuVsCpuValidation, GpuCpuFpTypes, );

TYPED_TEST(TestGpuVsCpuValidation, AgreeOnPass)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({8, 8});
    Tensor<TypeParam> impl({8, 8});

    fillWithRandomValues(ref, static_cast<TypeParam>(-1.0f), static_cast<TypeParam>(1.0f), 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    ref.memory().hostData();

    const auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        implHost[i] = static_cast<TypeParam>(static_cast<float>(refHost[i]) + 1e-7f);
    }

    const float atol = 1e-4f;
    const float rtol = 0.0f;

    const GpuFpReferenceValidation<TypeParam> gpuValidator(atol, rtol);
    const CpuFpReferenceValidation<TypeParam> cpuValidator(atol, rtol);

    const auto gpuResult = gpuValidator.allClose(ref, impl);
    const auto cpuResult = cpuValidator.allClose(ref, impl);

    ASSERT_EQ(gpuResult, cpuResult)
        << "GPU and CPU validators disagree: GPU=" << gpuResult << ", CPU=" << cpuResult;
}

TYPED_TEST(TestGpuVsCpuValidation, AgreeOnFail)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({8, 8});
    Tensor<TypeParam> impl({8, 8});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(2.0f);
    }

    const float atol = 1e-6f;
    const float rtol = 1e-6f;

    const GpuFpReferenceValidation<TypeParam> gpuValidator(atol, rtol);
    const CpuFpReferenceValidation<TypeParam> cpuValidator(atol, rtol);

    const auto gpuResult = gpuValidator.allClose(ref, impl);
    const auto cpuResult = cpuValidator.allClose(ref, impl);

    ASSERT_EQ(gpuResult, cpuResult)
        << "GPU and CPU validators disagree: GPU=" << gpuResult << ", CPU=" << cpuResult;
}

TEST(TestGpuVsCpuValidationFp64, AgreeBeyondFloatRangeAndResolution)
{
    SKIP_IF_NO_DEVICES();

    struct Case
    {
        double reference;
        double implementation;
        float atol;
        float rtol;
        bool expectedPass;
    };
    const double aboveFloatMax = 1e39;
    const std::vector<Case> cases = {
        {1e300, 1e300 * (1.0 + 5e-7), 0.0f, 1e-6f, true},
        {1e300, 1e301, 0.0f, 1e-6f, false},
        {1e300, -1e300, 0.0f, 1e-6f, false},
        {aboveFloatMax, aboveFloatMax * (1.0 + 5e-7), 0.0f, 1e-6f, true},
        {aboveFloatMax, 2.0 * aboveFloatMax, 0.0f, 1e-6f, false},
        {aboveFloatMax, 1.0, 0.0f, 1e-6f, false},
        {1.0, 1.0 + 1e-13, 1e-12f, 0.0f, true},
        {1.0, 1.0 + 1e-9, 1e-12f, 0.0f, false},
    };

    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(::testing::Message()
                     << "reference=" << testCase.reference
                     << " implementation=" << testCase.implementation << " atol=" << testCase.atol
                     << " rtol=" << testCase.rtol);

        Tensor<double> ref({1});
        Tensor<double> impl({1});
        ref.memory().hostData()[0] = testCase.reference;
        impl.memory().hostData()[0] = testCase.implementation;

        const GpuFpReferenceValidation<double> gpuValidator(testCase.atol, testCase.rtol);
        const CpuFpReferenceValidation<double> cpuValidator(testCase.atol, testCase.rtol);

        EXPECT_EQ(gpuValidator.allClose(ref, impl), testCase.expectedPass);
        EXPECT_EQ(cpuValidator.allClose(ref, impl), testCase.expectedPass);
    }
}

// ============================================================================
// Large tensor test
// ============================================================================

TEST(TestGpuFpValidationLargeTensor, LargeTensorExactMatch)
{
    SKIP_IF_NO_DEVICES();

    // Test with a reasonably large tensor (64K elements)
    Tensor<float> ref({64, 32, 32});
    Tensor<float> impl({64, 32, 32});

    fillWithRandomValues(ref, -1.0f, 1.0f, 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    ref.memory().hostData();

    const auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        implHost[i] = refHost[i];
    }

    const GpuFpReferenceValidation<float> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// ============================================================================
// Strided (unpacked) tensor validation tests
// ============================================================================

// Increment a multi-dimensional index counter (innermost-first).
// Returns false when all positions have been exhausted (wraps back to zero).
inline bool incrementIndices(std::vector<int64_t>& indices, const std::vector<int64_t>& dims)
{
    for(auto d = indices.size(); d-- > 0;)
    {
        if(++indices[d] < dims[d])
        {
            return true;
        }
        indices[d] = 0;
    }
    return false;
}

// Helper: copy data element-wise between two tensors with potentially different strides.
// Both tensors must have the same dims.
template <typename T>
void copyByLogicalIndex(Tensor<T>& dst, const Tensor<T>& src)
{
    const auto& dims = src.dims();
    std::vector<int64_t> indices(dims.size(), 0);
    for(size_t i = 0; i < src.elementCount(); ++i)
    {
        dst(indices) = src(indices);
        incrementIndices(indices, dims);
    }
}

template <typename T>
class TestGpuFpStridedValidation : public ::testing::Test
{
};

TYPED_TEST_SUITE(TestGpuFpStridedValidation, FpTypes, );

TYPED_TEST(TestGpuFpStridedValidation, StridedExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    // Non-contiguous strides: N-stride is 120 instead of 60, creating gaps
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    ASSERT_FALSE(ref.isPacked());

    // Fill ref with values via logical indices
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(static_cast<float>(i) * 0.1f);
        incrementIndices(indices, dims);
    }

    copyByLogicalIndex(impl, ref);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpStridedValidation, StridedMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    // Fill both with same data
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<TypeParam>(1.0f);
        ref(indices) = val;
        impl(indices) = val;

        incrementIndices(indices, dims);
    }

    // Inject mismatch at a specific logical position
    impl(1, 2, 3, 4) = static_cast<TypeParam>(999.0f);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpStridedValidation, RefPackedImplStridedPasses)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> implStrides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims); // packed NCHW
    Tensor<TypeParam> impl(dims, implStrides); // strided (gaps in N dim)

    ASSERT_TRUE(ref.isPacked());
    ASSERT_FALSE(impl.isPacked());

    // Fill ref with values
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(static_cast<float>(i) * 0.1f);

        incrementIndices(indices, dims);
    }

    // Copy by logical index so impl has the same logical values in NHWC layout
    copyByLogicalIndex(impl, ref);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// NCHW-packed and NHWC-packed are both packed, but pair different logical elements at
// the same memory offset. Only identical strides may take the linear fast path.
TYPED_TEST(TestGpuFpStridedValidation, DifferentlyPackedLayoutsCompareLogically)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> nhwcStrides = {60, 1, 15, 3};
    Tensor<TypeParam> ref(dims); // packed NCHW
    Tensor<TypeParam> impl(dims, nhwcStrides); // packed NHWC

    ASSERT_TRUE(ref.isPacked());
    ASSERT_TRUE(impl.isPacked());

    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(static_cast<float>(i) * 0.1f);

        incrementIndices(indices, dims);
    }
    copyByLogicalIndex(impl, ref);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpStridedValidation, StridedNaNFails)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    // Fill both with 1.0
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(1.0f);
        impl(indices) = static_cast<TypeParam>(1.0f);

        incrementIndices(indices, dims);
    }

    // Inject NaN at a position that would be missed if kernel used linear indexing
    impl(1, 2, 1, 3) = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

// Strided integer tests

template <typename T>
class TestGpuIntStridedValidation : public ::testing::Test
{
};

TYPED_TEST_SUITE(TestGpuIntStridedValidation, IntTypes, );

TYPED_TEST(TestGpuIntStridedValidation, StridedExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<TypeParam>(i % 10);
        ref(indices) = val;
        impl(indices) = val;

        incrementIndices(indices, dims);
    }

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntStridedValidation, StridedMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<TypeParam>(1);
        ref(indices) = val;
        impl(indices) = val;

        incrementIndices(indices, dims);
    }

    impl(1, 2, 3, 4) = static_cast<TypeParam>(9);

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_FALSE(validator.allClose(ref, impl));
}

// GPU vs CPU consistency for strided tensors

TYPED_TEST(TestGpuVsCpuValidation, StridedAgreeOnPass)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 4, 4, 4};
    const std::vector<int64_t> strides = {128, 16, 4, 1}; // N-stride doubled for gaps
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    // Fill with identical data via logical indices
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<TypeParam>(static_cast<float>(i) * 0.01f);
        ref(indices) = val;
        impl(indices) = static_cast<TypeParam>(static_cast<float>(val) + 1e-7f);

        incrementIndices(indices, dims);
    }

    const float atol = 1e-4f;
    const float rtol = 0.0f;

    const GpuFpReferenceValidation<TypeParam> gpuValidator(atol, rtol);
    const CpuFpReferenceValidation<TypeParam> cpuValidator(atol, rtol);

    const auto gpuResult = gpuValidator.allClose(ref, impl);
    const auto cpuResult = cpuValidator.allClose(ref, impl);

    ASSERT_EQ(gpuResult, cpuResult)
        << "GPU and CPU validators disagree (strided): GPU=" // NOLINT(readability-implicit-bool-conversion)
        << gpuResult << ", CPU=" << cpuResult;
}

TYPED_TEST(TestGpuVsCpuValidation, StridedAgreeOnFail)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 4, 4, 4};
    const std::vector<int64_t> strides = {128, 16, 4, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(1.0f);
        impl(indices) = static_cast<TypeParam>(2.0f);

        incrementIndices(indices, dims);
    }

    const float atol = 1e-6f;
    const float rtol = 1e-6f;

    const GpuFpReferenceValidation<TypeParam> gpuValidator(atol, rtol);
    const CpuFpReferenceValidation<TypeParam> cpuValidator(atol, rtol);

    const auto gpuResult = gpuValidator.allClose(ref, impl);
    const auto cpuResult = cpuValidator.allClose(ref, impl);

    ASSERT_EQ(gpuResult, cpuResult)
        << "GPU and CPU disagree (strided fail): GPU=" // NOLINT(readability-implicit-bool-conversion)
        << gpuResult << ", CPU=" << cpuResult;
}

// High-dimensional strided test

TEST(TestGpuFpValidationStrided, HighDimensionStridedPasses)
{
    SKIP_IF_NO_DEVICES();

    // 6D tensor with non-packed strides (stride[5]=2 instead of 1)
    const std::vector<int64_t> dims = {2, 2, 2, 2, 2, 3};
    const std::vector<int64_t> strides = {192, 96, 48, 24, 12, 2};
    Tensor<float> ref(dims, strides);
    Tensor<float> impl(dims, strides);

    ASSERT_FALSE(ref.isPacked());

    std::vector<int64_t> indices(6, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<float>(i) * 0.1f;
        ref(indices) = val;
        impl(indices) = val;

        incrementIndices(indices, dims);
    }

    const GpuFpReferenceValidation<float> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

} // namespace
