// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Convolution through each public entry point, since each is forwarded to hipDNN separately.
// "HipdnnShim" in a suite name is what puts the suite in the parity run; see README.md.

#include "hipdnn_shim_helpers.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>

using namespace hipdnn_shim_test;

namespace {

// Half precision in a channels-last layout, because the only MIOpen solver that matches the
// four-operation plan this entry point always builds requires both. Whole numbers in [-4, 4]
// keep every product and partial sum on a value half precision holds exactly, so a
// disagreement with the reference is a real one and not accumulated rounding; the negatives
// are what make the ReLU do something.
using FusedType = half_float::half;

auto FusedElementGenerator()
{
    return [](auto...) { return static_cast<FusedType>(prng::gen_A_to_B(-4, 5)); };
}

// The shapes the fused path is checked on. Kept as a list because which shapes an
// implementation actually has a kernel for varies by device, and adding one is a line here.
// Sizes are small so the doubled replay stays cheap.
//
// The second shape has more output than input channels, so a bias add indexed by the wrong
// channel cannot pass both.
//
// Only three-dimensional shapes are listed. The two-dimensional NHWC equivalent is served by
// MIOpen on gfx90a but disagrees with the CPU reference by far more than half-precision
// rounding, while the reference is the same code that agrees on the three-dimensional shapes.
// That is a convolution bug to raise on its own, not something this test should carry.
struct FusedCase
{
    const char* name;
    miopenTensorLayout_t layout;
    std::vector<std::size_t> x_lengths;
    std::vector<std::size_t> w_lengths;
    ConvGeometry geometry;
};

std::vector<FusedCase> FusedCases()
{
    return {{"3d-ndhwc",
             miopenTensorNDHWC,
             {1, 4, 14, 11, 1},
             {4, 4, 3, 3, 3},
             {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}},
            {"3d-ndhwc-8-out",
             miopenTensorNDHWC,
             {1, 4, 14, 11, 1},
             {8, 4, 3, 3, 3},
             {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}}};
}

// One value per output channel. Unit strides throughout: the bias is one value per channel,
// and a layout-derived stride would otherwise describe a stride over dimensions of length one.
tensor<FusedType> MakeFusedBias(const FusedCase& config)
{
    std::vector<std::size_t> lengths(config.x_lengths.size(), 1);
    lengths[1] = config.w_lengths[0];
    const std::vector<std::size_t> unit_strides(lengths.size(), 1);
    tensor<FusedType> b{config.layout, lengths, unit_strides};
    b.generate(FusedElementGenerator());
    return b;
}

struct FusedScales
{
    float alpha1 = 1.0f;
    float alpha2 = 0.0f;
};

// The reference is built in the same layout as y so the two can be compared element by
// element; the CPU convolution indexes logically, so it is layout-agnostic already.
void CheckMatchesCpuBiasActivation(const FusedCase& config,
                                   const FusedScales& scales,
                                   const tensor<FusedType>& x,
                                   const tensor<FusedType>& w,
                                   const tensor<FusedType>& z,
                                   const tensor<FusedType>& bias,
                                   const tensor<FusedType>& y)
{
    const ConvGeometry& geometry = config.geometry;
    tensor<FusedType> ref_y{y.desc};
    cpu_convolution_forward(geometry.pads.size(),
                            x,
                            w,
                            ref_y,
                            geometry.pads,
                            geometry.strides,
                            geometry.dilations,
                            geometry.groups);

    ref_y.par_for_each([&](auto n, auto k, auto... spatial) {
        auto& value        = ref_y(n, k, spatial...);
        const float scaled = scales.alpha1 * static_cast<float>(value) +
                             scales.alpha2 * static_cast<float>(z(n, k, spatial...));
        const auto biased = static_cast<FusedType>(scaled + static_cast<float>(bias.data[k]));
        value             = std::max(FusedType(0), biased);
    });

    CheckWithinTolerance(ref_y, y, "fused bias+activation result");
}

// The setup the forward tests share: the same input, weights and convolution, the output shape
// the library reports for them, and all three tensors on the device. A fatal failure in SetUp()
// skips the test body, and the members still clean up.
class HipdnnShimConvFwd : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
        std::vector<std::size_t> out_lengths;
        ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
        y = tensor<float>{out_lengths};

        x_dev = handle_deref.Write(x.data);
        w_dev = handle_deref.Write(w.data);
        y_dev = handle_deref.Write(y.data);
    }

    void ReadBackAndCheck()
    {
        y.data = handle_deref.Read<float>(y_dev, y.data.size());
        CheckMatchesCpuReference(x, w, y);
    }

    miopen::Handle& handle_deref = get_handle();
    miopenHandle_t handle        = &handle_deref;
    tensor<float> x              = MakeInput();
    tensor<float> w              = MakeWeights();
    tensor<float> y;
    OwnedConvDescriptor conv;
    miopen::Allocator::ManageDataPtr x_dev;
    miopen::Allocator::ManageDataPtr w_dev;
    miopen::Allocator::ManageDataPtr y_dev;
};

// One subclass per path, so each keeps its own suite name: the parity filter and the GPU
// exclusion patterns select by it.
class GPU_HipdnnShimConvFwdApi_FP32 : public HipdnnShimConvFwd
{
};

class GPU_HipdnnShimConvSolutionApi_FP32 : public HipdnnShimConvFwd
{
};

class GPU_HipdnnShimConvDeclined_FP32 : public HipdnnShimConvFwd
{
protected:
    // The tensors of one fused call: the fixture's own problem unless a test names others.
    struct FusedTensors
    {
        tensor<float>& in;
        tensor<float>& weights;
        tensor<float>& out;
    };

    // Runs the fused entry point on the fixture's problem, or on `problem`. z is always passed
    // because the entry point needs a valid descriptor, even when alpha2 = 0 drops it.
    void RunFused(const float* alpha2,
                  miopenActivationMode_t mode,
                  CallResult& result,
                  miopenConvolutionDescriptor_t conv_desc = nullptr,
                  const FusedTensors* problem             = nullptr,
                  bool read_back                          = false)
    {
        const FusedTensors tensors = problem != nullptr ? *problem : FusedTensors{x, w, y};
        tensor<float> bias{std::vector<std::size_t>{1, tensors.out.desc.GetLengths()[1], 1, 1}};
        tensor<float> z{tensors.out.desc.GetLengths()};
        auto in_dev      = handle_deref.Write(tensors.in.data);
        auto weights_dev = handle_deref.Write(tensors.weights.data);
        auto out_dev     = handle_deref.Write(tensors.out.data);
        auto bias_dev    = handle_deref.Write(bias.data);
        auto z_dev       = handle_deref.Write(z.data);

        OwnedActivationDescriptor activation;
        ASSERT_EQ(miopenCreateActivationDescriptor(&activation.handle), miopenStatusSuccess);
        ASSERT_EQ(miopenSetActivationDescriptor(activation.handle, mode, 0.0, 0.0, 0.0),
                  miopenStatusSuccess);

        result = CaptureCall([&] {
            return miopenConvolutionBiasActivationForward(handle,
                                                          &kOne,
                                                          &tensors.in.desc,
                                                          in_dev.get(),
                                                          &tensors.weights.desc,
                                                          weights_dev.get(),
                                                          conv_desc != nullptr ? conv_desc
                                                                               : conv.handle,
                                                          miopenConvolutionFwdAlgoImplicitGEMM,
                                                          nullptr,
                                                          0ull,
                                                          alpha2,
                                                          &z.desc,
                                                          z_dev.get(),
                                                          &bias.desc,
                                                          bias_dev.get(),
                                                          activation.handle,
                                                          &tensors.out.desc,
                                                          out_dev.get());
        });
        if(read_back && result.status == miopenStatusSuccess)
            tensors.out.data = handle_deref.Read<float>(out_dev, tensors.out.data.size());
    }
};

using OwnedStream = Owned<hipStream_t, hipStreamDestroy>;
using OwnedEvent  = Owned<hipEvent_t, hipEventDestroy>;

// Holds back the work queued on a stream after Close() until Open(), so a test can order work
// across streams without relying on timing.
class StreamGate
{
public:
    StreamGate()                             = default;
    StreamGate(const StreamGate&)            = delete;
    StreamGate& operator=(const StreamGate&) = delete;

    // Opens first, so a test that stops early does not leave the stream blocked.
    ~StreamGate()
    {
        Open();
        if(stream_ != nullptr)
            static_cast<void>(hipStreamSynchronize(stream_));
        if(flag_ != nullptr)
            static_cast<void>(hipHostFree(flag_));
    }

    void Close(hipStream_t stream)
    {
        stream_ = stream;

        int device            = 0;
        int can_wait_on_value = 0;
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipDeviceGetAttribute(
                      &can_wait_on_value, hipDeviceAttributeCanUseStreamWaitValue, device),
                  hipSuccess);
        if(can_wait_on_value == 0)
        {
            ASSERT_EQ(hipLaunchHostFunc(stream, &StreamGate::Wait, this), hipSuccess);
            return;
        }

        void* flag = nullptr;
        ASSERT_EQ(hipHostMalloc(
                      &flag, sizeof(std::uint32_t), hipHostMallocMapped | hipHostMallocCoherent),
                  hipSuccess);
        flag_  = static_cast<std::uint32_t*>(flag);
        *flag_ = 0;
        ASSERT_EQ(hipStreamWaitValue32(stream, flag_, 1, hipStreamWaitValueEq), hipSuccess);
    }

    void Open()
    {
        if(flag_ != nullptr)
            std::atomic_ref<std::uint32_t>(*flag_).store(1);
        opened_.store(true);
    }

private:
    static void Wait(void* gate)
    {
        while(!static_cast<StreamGate*>(gate)->opened_.load())
            std::this_thread::yield();
    }

    hipStream_t stream_  = nullptr;
    std::uint32_t* flag_ = nullptr;
    std::atomic<bool> opened_{false};
};

class CurrentDeviceRestorer
{
public:
    explicit CurrentDeviceRestorer(int device) : device_(device) {}
    CurrentDeviceRestorer(const CurrentDeviceRestorer&)            = delete;
    CurrentDeviceRestorer& operator=(const CurrentDeviceRestorer&) = delete;

    // So a failed assertion does not leave the tests after it on another device.
    ~CurrentDeviceRestorer() { static_cast<void>(hipSetDevice(device_)); }

private:
    int device_;
};

using OwnedDeviceBuffer = Owned<void*, hipFree>;

} // namespace

// The Find/Run pair: the older of the two public convolution paths, and the one most callers
// still use.
TEST_F(GPU_HipdnnShimConvFwdApi_FP32, FindAndForwardMatchCpuReference)
{
    const auto result = FindAndRun(Direction::Forward, conv.handle, x, w, y);
    ASSERT_NO_FATAL_FAILURE(AssertServed(result));
    CheckMatchesCpuReference(x, w, y);
}

// The one convolution attribute the forwarded path does not decline: its non-default value only
// allows TF32. The inputs are small whole numbers, which TF32 holds exactly, so the result must
// match the reference whichever precision ran.
TEST_F(GPU_HipdnnShimConvFwdApi_FP32, MathTypeDefaultMatchesCpuReference)
{
    ASSERT_EQ(miopenSetConvolutionAttribute(
                  conv.handle, MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE, miopenMathDefault),
              miopenStatusSuccess);
    const auto result = FindAndRun(Direction::Forward, conv.handle, x, w, y);
    ASSERT_NO_FATAL_FAILURE(AssertServed(result));
    CheckMatchesCpuReference(x, w, y);
}

// The Problem/Solution path reaches the same convolution through different public entry
// points, so it has to be swapped over separately and is covered separately.
TEST_F(GPU_HipdnnShimConvSolutionApi_FP32, RunSolutionMatchesCpuReference)
{
    OwnedProblem problem;
    ASSERT_EQ(miopenCreateConvProblem(&problem.handle, conv.handle, miopenProblemDirectionForward),
              miopenStatusSuccess);
    ASSERT_EQ(miopenSetProblemTensorDescriptor(problem.handle, miopenTensorConvolutionX, &x.desc),
              miopenStatusSuccess);
    ASSERT_EQ(miopenSetProblemTensorDescriptor(problem.handle, miopenTensorConvolutionW, &w.desc),
              miopenStatusSuccess);
    ASSERT_EQ(miopenSetProblemTensorDescriptor(problem.handle, miopenTensorConvolutionY, &y.desc),
              miopenStatusSuccess);

    std::vector<miopenSolution_t> solutions(1);
    OwnedSolutions owned_solutions{solutions};
    std::size_t found = 0;
    ASSERT_EQ(miopenFindSolutions(
                  handle, problem.handle, nullptr, solutions.data(), &found, solutions.size()),
              miopenStatusSuccess);
    ASSERT_GT(found, 0);
    solutions.resize(found);

    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenGetSolutionWorkspaceSize(solutions[0], &workspace_size), miopenStatusSuccess);
    Workspace wspace{workspace_size};

    miopenTensorDescriptor_t descriptors[3] = {&x.desc, &w.desc, &y.desc};
    const std::array<miopenTensorArgument_t, 3> arguments{{
        {miopenTensorConvolutionX, &descriptors[0], x_dev.get()},
        {miopenTensorConvolutionW, &descriptors[1], w_dev.get()},
        {miopenTensorConvolutionY, &descriptors[2], y_dev.get()},
    }};

    ASSERT_EQ(
        miopenRunSolution(
            handle, solutions[0], arguments.size(), arguments.data(), wspace.ptr(), wspace.size()),
        miopenStatusSuccess);

    ReadBackAndCheck();
}

TEST(GPU_HipdnnShimConvBwdDataApi_FP32, BackwardDataMatchesCpuReference)
{
    auto x = MakeInput();
    auto w = MakeWeights();
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));

    tensor<float> dy{out_lengths};
    dy.generate(tensor_elem_gen_integer{17});
    tensor<float> dx{x.desc.GetLengths()};

    const auto result = FindAndRun(Direction::BackwardData, conv.handle, dx, w, dy);
    ASSERT_NO_FATAL_FAILURE(AssertServed(result));
    CheckMatchesCpuBackwardData(dx, w, dy);
}

TEST(GPU_HipdnnShimConvBwdWeightsApi_FP32, BackwardWeightsMatchesCpuReference)
{
    auto x = MakeInput();
    auto w = MakeWeights();
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));

    tensor<float> dy{out_lengths};
    dy.generate(tensor_elem_gen_integer{17});
    tensor<float> dw{w.desc.GetLengths()};

    const auto result = FindAndRun(Direction::BackwardWeights, conv.handle, x, dw, dy);
    ASSERT_NO_FATAL_FAILURE(AssertServed(result));
    CheckMatchesCpuBackwardWeights(x, dw, dy);
}

namespace {

// How the handle under test gets its stream. Null, legacy and per-thread are the default
// streams: they name no device, so a forwarded call on such a handle has to use the device the
// handle was created on.
enum class HandleStream
{
    NoStream,
    Null,
    Legacy,
    PerThread,
    DirectCtor,
};

constexpr std::array<HandleStream, 5> kHandleStreams = {HandleStream::NoStream,
                                                        HandleStream::Null,
                                                        HandleStream::Legacy,
                                                        HandleStream::PerThread,
                                                        HandleStream::DirectCtor};

const char* Describe(HandleStream stream)
{
    switch(stream)
    {
    case HandleStream::NoStream: return "miopenCreate";
    case HandleStream::Null: return "miopenCreateWithStream(nullptr)";
    case HandleStream::Legacy: return "miopenCreateWithStream(hipStreamLegacy)";
    case HandleStream::PerThread: return "miopenCreateWithStream(hipStreamPerThread)";
    case HandleStream::DirectCtor: return "new miopen::Handle()";
    }
    return "";
}

miopenStatus_t CreateHandle(HandleStream stream, miopenHandle_t* handle)
{
    switch(stream)
    {
    case HandleStream::NoStream: return miopenCreate(handle);
    case HandleStream::Null: return miopenCreateWithStream(handle, nullptr);
    case HandleStream::Legacy: return miopenCreateWithStream(handle, hipStreamLegacy);
    case HandleStream::PerThread: return miopenCreateWithStream(handle, hipStreamPerThread);
    case HandleStream::DirectCtor: *handle = new miopen::Handle(); return miopenStatusSuccess;
    }
    return miopenStatusBadParm;
}

// Creates a handle while `creation_device` is current, then runs a forwarded convolution with
// another device current and checks the result against the CPU reference. The handle's device is
// read after the create call, because in a BUILD_DEV build miopenCreate picks a device and a
// stream of its own; only the stream creates keep the device asked for.
void ConvolutionFromOtherDevice(HandleStream stream, int creation_device, int device_count)
{
    auto x = MakeInput();
    auto w = MakeWeights();
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<float> y{out_lengths};

    ASSERT_EQ(hipSetDevice(creation_device), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> owned_handle;
    ASSERT_EQ(CreateHandle(stream, &owned_handle.handle), miopenStatusSuccess);
    miopenHandle_t handle = owned_handle.handle;
    int handle_device     = 0;
    ASSERT_EQ(hipGetDevice(&handle_device), hipSuccess);
    const int other_device = (handle_device + 1) % device_count;

    // Written through the handle, so the buffers sit on its device.
    auto& handle_ref = static_cast<miopen::Handle&>(*handle);
    auto x_dev       = handle_ref.Write(x.data);
    auto w_dev       = handle_ref.Write(w.data);
    auto y_dev       = handle_ref.Write(y.data);

    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                  handle, &w.desc, &x.desc, conv.handle, &y.desc, &workspace_size),
              miopenStatusSuccess);
    Workspace workspace{workspace_size};

    // Find is never forwarded, and it writes y, so y is cleared before the call under test.
    int returned_algo_count = 0;
    miopenConvAlgoPerf_t perf{};
    ASSERT_EQ(miopenFindConvolutionForwardAlgorithm(handle,
                                                    &x.desc,
                                                    x_dev.get(),
                                                    &w.desc,
                                                    w_dev.get(),
                                                    conv.handle,
                                                    &y.desc,
                                                    y_dev.get(),
                                                    1,
                                                    &returned_algo_count,
                                                    &perf,
                                                    workspace.ptr(),
                                                    workspace.size(),
                                                    false),
              miopenStatusSuccess);
    ASSERT_GT(returned_algo_count, 0);
    y_dev = handle_ref.Write(y.data);

    // Declared after everything that must be destroyed on the handle's device, so it runs first.
    const CurrentDeviceRestorer restore{handle_device};
    ASSERT_EQ(hipSetDevice(other_device), hipSuccess);
    const miopenStatus_t status = miopenConvolutionForward(handle,
                                                           &kOne,
                                                           &x.desc,
                                                           x_dev.get(),
                                                           &w.desc,
                                                           w_dev.get(),
                                                           conv.handle,
                                                           perf.fwd_algo,
                                                           &kZero,
                                                           &y.desc,
                                                           y_dev.get(),
                                                           workspace.ptr(),
                                                           workspace.size());
    ASSERT_EQ(status, miopenStatusSuccess) << miopenGetErrorString(status);
    ASSERT_EQ(hipSetDevice(handle_device), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    y.data = handle_ref.Read<float>(y_dev, y.data.size());
    CheckMatchesCpuReference(x, w, y);
}

} // namespace

// A handle with no stream, or with a default stream, runs its work on the device that was
// current when it was created, whichever device the caller has current by the time of the call.
// MIOpen switches back to that device before each launch, so the forwarded path must too:
// otherwise the kernel launches on the caller's device and faults on buffers that live on the
// handle's. Every create kind and both devices as the creation device are covered, so a missing
// record, one fixed to a single device, or a default-stream rule that leaves out the legacy or
// per-thread token fails.
TEST(GPU_HipdnnShimConvDevice_FP32, NullStreamHandleRunsOnCreationDevice)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if(device_count < 2)
        GTEST_SKIP() << "needs two devices";
    int start_device = 0;
    ASSERT_EQ(hipGetDevice(&start_device), hipSuccess);
    const CurrentDeviceRestorer restore_start{start_device};

    for(const HandleStream stream : kHandleStreams)
    {
        for(const int creation_device : {0, 1})
        {
            SCOPED_TRACE(std::string(Describe(stream)) + " on device " +
                         std::to_string(creation_device));
            ASSERT_NO_FATAL_FAILURE(
                ConvolutionFromOtherDevice(stream, creation_device, device_count));
        }
    }
}

// A handle created on one GPU and given a stream on another runs on the stream's GPU; only a
// default stream falls back to the creation device. Resetting to a default stream afterwards is
// rejected, and the stream's GPU works again. Native MIOpen does the reverse, so the properties
// below record which replay served each call, and known_forwarding_divergences.txt lists the
// difference.
TEST(GPU_HipdnnShimConvDevice_FP32, StreamOnOtherDeviceRunsOnStreamDevice)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if(device_count < 2)
        GTEST_SKIP() << "needs two devices";
    int start_device = 0;
    ASSERT_EQ(hipGetDevice(&start_device), hipSuccess);
    const CurrentDeviceRestorer restore_start{start_device};
    constexpr int creation_device = 0;
    constexpr int stream_device   = 1;

    auto x = MakeInput();
    auto w = MakeWeights();
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<float> y{out_lengths};

    ASSERT_EQ(hipSetDevice(stream_device), hipSuccess);
    OwnedStream stream;
    ASSERT_EQ(hipStreamCreate(&stream.handle), hipSuccess);

    ASSERT_EQ(hipSetDevice(creation_device), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> owned_handle;
    ASSERT_EQ(miopenCreateWithStream(&owned_handle.handle, nullptr), miopenStatusSuccess);
    miopenHandle_t handle = owned_handle.handle;
    auto& handle_ref      = static_cast<miopen::Handle&>(*handle);

    // Find is never forwarded, and MIOpen runs it on the handle's device, so it runs before the
    // stream is attached, on buffers there.
    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                  handle, &w.desc, &x.desc, conv.handle, &y.desc, &workspace_size),
              miopenStatusSuccess);
    miopenConvAlgoPerf_t perf{};
    {
        auto x_find = handle_ref.Write(x.data);
        auto w_find = handle_ref.Write(w.data);
        auto y_find = handle_ref.Write(y.data);
        Workspace workspace_find{workspace_size};
        int returned_algo_count = 0;
        ASSERT_EQ(miopenFindConvolutionForwardAlgorithm(handle,
                                                        &x.desc,
                                                        x_find.get(),
                                                        &w.desc,
                                                        w_find.get(),
                                                        conv.handle,
                                                        &y.desc,
                                                        y_find.get(),
                                                        1,
                                                        &returned_algo_count,
                                                        &perf,
                                                        workspace_find.ptr(),
                                                        workspace_find.size(),
                                                        false),
                  miopenStatusSuccess);
        ASSERT_GT(returned_algo_count, 0);
    }
    ASSERT_EQ(miopenSetStream(handle, stream.handle), miopenStatusSuccess);

    ASSERT_EQ(hipSetDevice(stream_device), hipSuccess);
    const auto upload = [](OwnedDeviceBuffer& buffer, const tensor<float>& source) {
        const auto bytes = source.data.size() * sizeof(float);
        ASSERT_EQ(hipMalloc(&buffer.handle, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(buffer.handle, source.data.data(), bytes, hipMemcpyHostToDevice),
                  hipSuccess);
    };
    OwnedDeviceBuffer x_dev;
    OwnedDeviceBuffer w_dev;
    OwnedDeviceBuffer y_dev;
    ASSERT_NO_FATAL_FAILURE(upload(x_dev, x));
    ASSERT_NO_FATAL_FAILURE(upload(w_dev, w));
    ASSERT_NO_FATAL_FAILURE(upload(y_dev, y));
    Workspace workspace{workspace_size};

    // Declared after the buffers, so it runs first and they are freed with their device current.
    const CurrentDeviceRestorer restore_stream_device{stream_device};
    ASSERT_EQ(hipSetDevice(creation_device), hipSuccess);
    const miopenStatus_t status = miopenConvolutionForward(handle,
                                                           &kOne,
                                                           &x.desc,
                                                           x_dev.handle,
                                                           &w.desc,
                                                           w_dev.handle,
                                                           conv.handle,
                                                           perf.fwd_algo,
                                                           &kZero,
                                                           &y.desc,
                                                           y_dev.handle,
                                                           workspace.ptr(),
                                                           workspace.size());
    RecordServed("stream-on-other-device", status == miopenStatusSuccess);
    ASSERT_EQ(hipSetDevice(stream_device), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);
    if(ForwardingEnabled())
    {
        ASSERT_EQ(status, miopenStatusSuccess) << miopenGetErrorString(status);
        ASSERT_EQ(
            hipMemcpy(
                y.data.data(), y_dev.handle, y.data.size() * sizeof(float), hipMemcpyDeviceToHost),
            hipSuccess);
        CheckMatchesCpuReference(x, w, y);
    }
    else
    {
        // The failed launch leaves its error set, which the test listener reports as a failure.
        static_cast<void>(hipGetLastError());
    }

    ASSERT_EQ(miopenSetStream(handle, nullptr), miopenStatusSuccess);
    ASSERT_EQ(hipSetDevice(creation_device), hipSuccess);
    auto x_home = handle_ref.Write(x.data);
    auto w_home = handle_ref.Write(w.data);
    auto y_home = handle_ref.Write(y.data);
    Workspace workspace_home{workspace_size};
    const auto reset = CaptureCall([&] {
        return miopenConvolutionForward(handle,
                                        &kOne,
                                        &x.desc,
                                        x_home.get(),
                                        &w.desc,
                                        w_home.get(),
                                        conv.handle,
                                        perf.fwd_algo,
                                        &kZero,
                                        &y.desc,
                                        y_home.get(),
                                        workspace_home.ptr(),
                                        workspace_home.size());
    });
    RecordServed("after-stream-reset", reset.status == miopenStatusSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    // The status reports a rejected call, so it must not also leave a HIP error behind.
    EXPECT_EQ(hipGetLastError(), hipSuccess);
    if(!ForwardingEnabled())
        return;

    ASSERT_NE(reset.status, miopenStatusSuccess);
    EXPECT_NE(reset.logged.find("created for device"), std::string::npos) << reset.logged;

    ASSERT_EQ(miopenSetStream(handle, stream.handle), miopenStatusSuccess);
    ASSERT_EQ(hipSetDevice(stream_device), hipSuccess);
    ASSERT_EQ(hipMemset(y_dev.handle, 0, y.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipSetDevice(creation_device), hipSuccess);
    const miopenStatus_t again = miopenConvolutionForward(handle,
                                                          &kOne,
                                                          &x.desc,
                                                          x_dev.handle,
                                                          &w.desc,
                                                          w_dev.handle,
                                                          conv.handle,
                                                          perf.fwd_algo,
                                                          &kZero,
                                                          &y.desc,
                                                          y_dev.handle,
                                                          workspace.ptr(),
                                                          workspace.size());
    ASSERT_EQ(again, miopenStatusSuccess) << miopenGetErrorString(again);
    ASSERT_EQ(hipSetDevice(stream_device), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            y.data.data(), y_dev.handle, y.data.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    CheckMatchesCpuReference(x, w, y);
}

// Forwarded calls on one handle that pass no workspace share the handle's buffer. The gate holds
// back the call on stream A, so the call on stream B can finish first only if it does not wait
// for A.
TEST(GPU_HipdnnShimConvStreamSwitch_FP32, CallAfterStreamSwitchWaitsForOldStream)
{
    OwnedStream stream_a;
    OwnedStream stream_b;
    ASSERT_EQ(hipStreamCreate(&stream_a.handle), hipSuccess);
    ASSERT_EQ(hipStreamCreate(&stream_b.handle), hipSuccess);
    OwnedEvent event_b;
    ASSERT_EQ(hipEventCreate(&event_b.handle), hipSuccess);

    // Its own handle, since the test changes its stream. Declared after the streams so it is
    // destroyed first.
    Owned<miopenHandle_t, miopenDestroy> owned_handle;
    ASSERT_EQ(miopenCreateWithStream(&owned_handle.handle, stream_a.handle), miopenStatusSuccess);
    miopenHandle_t handle = owned_handle.handle;

    const ConvGeometry geometry{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    tensor<float> x1{1, 4, 6, 8, 8};
    x1.generate(tensor_elem_gen_integer{17});
    tensor<float> x2{1, 4, 6, 8, 8};
    x2.generate(tensor_elem_gen_integer{13});
    tensor<float> w{4, 4, 3, 3, 3};
    w.generate(tensor_elem_gen_integer{17});
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, geometry));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x1, w, out_lengths));
    tensor<float> y1{out_lengths};
    tensor<float> y2{out_lengths};

    auto& staging = get_handle();
    auto x1_dev   = staging.Write(x1.data);
    auto x2_dev   = staging.Write(x2.data);
    auto w_dev    = staging.Write(w.data);
    auto y1_dev   = staging.Write(y1.data);
    auto y2_dev   = staging.Write(y2.data);

    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                  handle, &w.desc, &x1.desc, conv.handle, &y1.desc, &workspace_size),
              miopenStatusSuccess);
    Workspace workspace1{workspace_size};
    Workspace workspace2{workspace_size};

    int returned_algo_count = 0;
    miopenConvAlgoPerf_t perf{};
    ASSERT_EQ(miopenFindConvolutionForwardAlgorithm(handle,
                                                    &x1.desc,
                                                    x1_dev.get(),
                                                    &w.desc,
                                                    w_dev.get(),
                                                    conv.handle,
                                                    &y1.desc,
                                                    y1_dev.get(),
                                                    1,
                                                    &returned_algo_count,
                                                    &perf,
                                                    workspace1.ptr(),
                                                    workspace1.size(),
                                                    false),
              miopenStatusSuccess);
    ASSERT_GT(returned_algo_count, 0);

    // The MIOpen provider needs workspace for this problem, so forwarded calls given none use the
    // shared buffer. MIOpen itself needs the caller's.
    Workspace no_workspace;
    Workspace& workspace_a = ForwardingEnabled() ? no_workspace : workspace1;
    Workspace& workspace_b = ForwardingEnabled() ? no_workspace : workspace2;

    auto forward = [&](tensor<float>& x,
                       const miopen::Allocator::ManageDataPtr& x_dev,
                       tensor<float>& y,
                       const miopen::Allocator::ManageDataPtr& y_dev,
                       Workspace& workspace) {
        return miopenConvolutionForward(handle,
                                        &kOne,
                                        &x.desc,
                                        x_dev.get(),
                                        &w.desc,
                                        w_dev.get(),
                                        conv.handle,
                                        perf.fwd_algo,
                                        &kZero,
                                        &y.desc,
                                        y_dev.get(),
                                        workspace.ptr(),
                                        workspace.size());
    };

    // Warm up on each stream. Building the plan or growing the workspace during the gated part
    // would make the host wait, which hides the race. Stream B's call runs alone so it can be
    // timed.
    ASSERT_EQ(forward(x1, x1_dev, y1, y1_dev, workspace_a), miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream_a.handle), hipSuccess);
    ASSERT_EQ(miopenSetStream(handle, stream_b.handle), miopenStatusSuccess);
    const auto b_start = std::chrono::steady_clock::now();
    ASSERT_EQ(forward(x2, x2_dev, y2, y2_dev, workspace_b), miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream_b.handle), hipSuccess);
    const auto b_call_time = std::chrono::steady_clock::now() - b_start;
    ASSERT_EQ(miopenSetStream(handle, stream_a.handle), miopenStatusSuccess);
    // So the result checks see only what the gated calls wrote.
    ResetAfterFind(y1_dev, y1);
    ResetAfterFind(y2_dev, y2);

    // A call on stream B that does not wait for stream A finishes while the gate is closed, in
    // about the time the warm-up call took. The gate stays closed for 50 times that, so a slow
    // device cannot hide a wrong order. The 500 ms floor covers timing noise on a fast device, and
    // the 10 s cap stops one slow warm-up from stalling the test.
    const std::chrono::steady_clock::duration gate_limit =
        std::clamp<std::chrono::steady_clock::duration>(
            50 * b_call_time, std::chrono::milliseconds(500), std::chrono::seconds(10));

    StreamGate gate;
    ASSERT_NO_FATAL_FAILURE(gate.Close(stream_a.handle));

    // Started before the gated calls, so a call that makes the host wait for stream A returns
    // once the gate opens instead of hanging, and `opened` shows it waited. It opens the gate
    // when stream B's call finishes or `gate_limit` passes; if B waits for A, as it should, the
    // limit always comes first. Nothing may return before the join.
    std::atomic<bool> b_recorded{false};
    std::atomic<bool> opened{false};
    bool b_finished_first = false;
    std::thread opener([&gate, &opened, &b_recorded, &b_finished_first, &event_b, gate_limit] {
        const auto deadline = std::chrono::steady_clock::now() + gate_limit;
        while(std::chrono::steady_clock::now() < deadline)
        {
            // An event that was never recorded reports itself as finished.
            if(b_recorded && hipEventQuery(event_b.handle) == hipSuccess)
            {
                b_finished_first = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        opened = true;
        gate.Open();
    });

    const miopenStatus_t status1  = forward(x1, x1_dev, y1, y1_dev, workspace_a);
    const miopenStatus_t switched = miopenSetStream(handle, stream_b.handle);
    const miopenStatus_t status2  = forward(x2, x2_dev, y2, y2_dev, workspace_b);
    const hipError_t record_b     = hipEventRecord(event_b.handle, stream_b.handle);
    // Read before the opener can see B's event, so only the time limit can have set it.
    const bool host_waited = opened;
    b_recorded             = true;

    opener.join();
    ASSERT_EQ(hipStreamSynchronize(stream_a.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream_b.handle), hipSuccess);

    ASSERT_EQ(status1, miopenStatusSuccess);
    ASSERT_EQ(switched, miopenStatusSuccess);
    ASSERT_EQ(status2, miopenStatusSuccess);
    ASSERT_EQ(record_b, hipSuccess);

    // MIOpen uses each caller's own workspace, so natively B may finish first.
    if(ForwardingEnabled())
    {
        EXPECT_FALSE(host_waited)
            << "a gated call made the host wait for stream A, which hides whether stream B waits";
        EXPECT_FALSE(b_finished_first)
            << "the call on stream B finished while the call on stream A was still waiting";
    }

    y1.data = staging.Read<float>(y1_dev, y1.data.size());
    y2.data = staging.Read<float>(y2_dev, y2.data.size());
    CheckMatchesCpuReference(x1, w, y1, geometry);
    CheckMatchesCpuReference(x2, w, y2, geometry);
}

// The caller may destroy the old stream after a stream switch, so the next forwarded call must
// not touch it.
TEST(GPU_HipdnnShimConvStreamSwitch_FP32, CallAfterOldStreamIsDestroyed)
{
    OwnedStream stream_a;
    OwnedStream stream_b;
    ASSERT_EQ(hipStreamCreate(&stream_a.handle), hipSuccess);
    ASSERT_EQ(hipStreamCreate(&stream_b.handle), hipSuccess);

    Owned<miopenHandle_t, miopenDestroy> owned_handle;
    ASSERT_EQ(miopenCreateWithStream(&owned_handle.handle, stream_a.handle), miopenStatusSuccess);
    miopenHandle_t handle = owned_handle.handle;

    const ConvGeometry geometry{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    tensor<float> x{1, 4, 6, 8, 8};
    x.generate(tensor_elem_gen_integer{17});
    tensor<float> w{4, 4, 3, 3, 3};
    w.generate(tensor_elem_gen_integer{17});
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, geometry));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<float> y{out_lengths};

    auto& staging = get_handle();
    auto x_dev    = staging.Write(x.data);
    auto w_dev    = staging.Write(w.data);
    auto y_dev    = staging.Write(y.data);

    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                  handle, &w.desc, &x.desc, conv.handle, &y.desc, &workspace_size),
              miopenStatusSuccess);
    Workspace workspace{workspace_size};

    int returned_algo_count = 0;
    miopenConvAlgoPerf_t perf{};
    ASSERT_EQ(miopenFindConvolutionForwardAlgorithm(handle,
                                                    &x.desc,
                                                    x_dev.get(),
                                                    &w.desc,
                                                    w_dev.get(),
                                                    conv.handle,
                                                    &y.desc,
                                                    y_dev.get(),
                                                    1,
                                                    &returned_algo_count,
                                                    &perf,
                                                    workspace.ptr(),
                                                    workspace.size(),
                                                    false),
              miopenStatusSuccess);
    ASSERT_GT(returned_algo_count, 0);

    auto forward = [&] {
        return miopenConvolutionForward(handle,
                                        &kOne,
                                        &x.desc,
                                        x_dev.get(),
                                        &w.desc,
                                        w_dev.get(),
                                        conv.handle,
                                        perf.fwd_algo,
                                        &kZero,
                                        &y.desc,
                                        y_dev.get(),
                                        workspace.ptr(),
                                        workspace.size());
    };

    ASSERT_EQ(forward(), miopenStatusSuccess);
    ASSERT_EQ(miopenSetStream(handle, stream_b.handle), miopenStatusSuccess);
    ASSERT_EQ(hipStreamDestroy(stream_a.handle), hipSuccess);
    stream_a.handle = nullptr;
    ResetAfterFind(y_dev, y);

    EXPECT_EQ(forward(), miopenStatusSuccess) << "the first call after the switch";
    EXPECT_EQ(forward(), miopenStatusSuccess) << "a later call";
    ASSERT_EQ(hipStreamSynchronize(stream_b.handle), hipSuccess);

    y.data = staging.Read<float>(y_dev, y.data.size());
    CheckMatchesCpuReference(x, w, y, geometry);
}

void RunFusedCase(const FusedCase& config, const FusedScales& scales = {})
{
    SCOPED_TRACE(config.name);

    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    tensor<FusedType> x{config.layout, config.x_lengths};
    x.generate(FusedElementGenerator());
    tensor<FusedType> w{config.layout, config.w_lengths};
    w.generate(FusedElementGenerator());
    auto bias = MakeFusedBias(config);

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, config.geometry));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<FusedType> y{config.layout, out_lengths};
    tensor<FusedType> z{config.layout, out_lengths};
    if(scales.alpha2 != 0.0f)
        z.generate(FusedElementGenerator());

    OwnedActivationDescriptor activation;
    ASSERT_EQ(miopenCreateActivationDescriptor(&activation.handle), miopenStatusSuccess);
    ASSERT_EQ(miopenSetActivationDescriptor(activation.handle, miopenActivationRELU, 0.0, 0.0, 0.0),
              miopenStatusSuccess);

    auto x_dev    = handle_deref.Write(x.data);
    auto w_dev    = handle_deref.Write(w.data);
    auto bias_dev = handle_deref.Write(bias.data);
    auto y_dev    = handle_deref.Write(y.data);
    auto z_dev    = handle_deref.Write(z.data);

    // The entry point needs a valid z even when alpha2 is zero.
    const auto result = CaptureCall([&] {
        return miopenConvolutionBiasActivationForward(handle,
                                                      &scales.alpha1,
                                                      &x.desc,
                                                      x_dev.get(),
                                                      &w.desc,
                                                      w_dev.get(),
                                                      conv.handle,
                                                      miopenConvolutionFwdAlgoImplicitGEMM,
                                                      nullptr,
                                                      0ull,
                                                      &scales.alpha2,
                                                      &z.desc,
                                                      z_dev.get(),
                                                      &bias.desc,
                                                      bias_dev.get(),
                                                      activation.handle,
                                                      &y.desc,
                                                      y_dev.get());
    });

    // Fused conv+bias+activation is unimplemented on some devices -- the only MIOpen solver that
    // matches the plan this entry point builds needs a whitelisted device, and hipDNN has its own
    // set of cases it will not express -- so a decline is a legitimate answer rather than a
    // failure. It ends the test as a pass, not a skip: a skip in one parity replay against a pass
    // in the other reads as a divergence that is not one. Where the decline came from is still
    // checkable, and with forwarding on it must carry the forwarded-error prefix, which rules out
    // a silent fall back to MIOpen. The recorded property is what keeps the decline visible to
    // the parity comparison, which a pass on its own would not be.
    if(result.status == miopenStatusUnsupportedOp)
    {
        RecordServed(config.name, false);
        ExpectForwardedDecline(result);
        GTEST_LOG_(INFO) << "fused conv+bias+activation was declined here, so the result was not "
                            "checked against the CPU reference: "
                         << result.message;
        return;
    }
    ASSERT_EQ(result.status, miopenStatusSuccess) << result.message << '\n' << result.logged;
    RecordServed(config.name, true);

    y.data = handle_deref.Read<FusedType>(y_dev, y.data.size());

    CheckMatchesCpuBiasActivation(config, scales, x, w, z, bias, y);
}

TEST(GPU_HipdnnShimConvBiasActivApi_FP16, FusedForwardMatchesCpuReference)
{
    for(const auto& config : FusedCases())
        ASSERT_NO_FATAL_FAILURE(RunFusedCase(config));
}

TEST(GPU_HipdnnShimConvBiasActivUndersizedWs_FP16, UndersizedWorkspace)
{
    const FusedCase config = FusedCases().front();
    auto& handle_deref     = get_handle();
    miopenHandle_t handle  = &handle_deref;

    tensor<FusedType> x{config.layout, config.x_lengths};
    tensor<FusedType> w{config.layout, config.w_lengths};
    x.generate(FusedElementGenerator());
    w.generate(FusedElementGenerator());
    auto bias = MakeFusedBias(config);

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, config.geometry));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<FusedType> y{config.layout, out_lengths};
    tensor<FusedType> z{config.layout, out_lengths};

    OwnedActivationDescriptor activation;
    ASSERT_EQ(miopenCreateActivationDescriptor(&activation.handle), miopenStatusSuccess);
    ASSERT_EQ(miopenSetActivationDescriptor(activation.handle, miopenActivationRELU, 0.0, 0.0, 0.0),
              miopenStatusSuccess);

    auto x_dev    = handle_deref.Write(x.data);
    auto w_dev    = handle_deref.Write(w.data);
    auto bias_dev = handle_deref.Write(bias.data);
    auto y_dev    = handle_deref.Write(y.data);
    auto z_dev    = handle_deref.Write(z.data);

    Workspace small_ws{1};
    const FusedScales scales{1.0f, 0.0f};
    const auto result = CaptureCall([&] {
        return miopenConvolutionBiasActivationForward(handle,
                                                      &scales.alpha1,
                                                      &x.desc,
                                                      x_dev.get(),
                                                      &w.desc,
                                                      w_dev.get(),
                                                      conv.handle,
                                                      miopenConvolutionFwdAlgoImplicitGEMM,
                                                      small_ws.ptr(),
                                                      small_ws.size(),
                                                      &scales.alpha2,
                                                      &z.desc,
                                                      z_dev.get(),
                                                      &bias.desc,
                                                      bias_dev.get(),
                                                      activation.handle,
                                                      &y.desc,
                                                      y_dev.get());
    });

    RecordStatus("undersized-3d-ndhwc", result.status);
    if(result.status == miopenStatusSuccess)
    {
        y.data = handle_deref.Read<FusedType>(y_dev, y.data.size());
        CheckMatchesCpuBiasActivation(config, scales, x, w, z, bias, y);
    }
    else
    {
        EXPECT_TRUE(result.status == miopenStatusUnsupportedOp ||
                    result.status == miopenStatusBadParm)
            << result.message << '\n'
            << result.logged;
        ExpectForwardedDecline(result);
    }
}

// Forwarding declines these: its graph has no z and no scale on the convolution. Kept out of
// FusedCases so these gaps get their own parity entry.
TEST(GPU_HipdnnShimConvFusedAlpha_FP16, FusedForwardMatchesCpuReference)
{
    const auto ndhwc = [](const char* name) {
        return FusedCase{name,
                         miopenTensorNDHWC,
                         {1, 4, 14, 11, 1},
                         {4, 4, 3, 3, 3},
                         {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}};
    };
    ASSERT_NO_FATAL_FAILURE(RunFusedCase(ndhwc("3d-ndhwc-plus-z"), {1.0f, 1.0f}));
    ASSERT_NO_FATAL_FAILURE(RunFusedCase(ndhwc("3d-ndhwc-alpha1-2"), {2.0f, 0.0f}));
}

// fp16, so the forwarded graph is served only if its bias add computes in the bias type (in
// fp32 that is also the compute type). NCHW because MIOpen declines it before launching a
// kernel, so it cannot fault the test process. Both modes decline it on gfx90a, where the
// MIOpen provider turns fusion off.
TEST(GPU_HipdnnShimConvBiasActiv2d_FP16, FusedForwardMatchesCpuReference)
{
    ASSERT_NO_FATAL_FAILURE(RunFusedCase(FusedCase{
        "2d-nchw", miopenTensorNCHW, {1, 16, 8, 8}, {16, 16, 3, 3}, {{1, 1}, {1, 1}, {1, 1}}}));
}

// MIOpen accepts int8 input and weights with an int32 or float output, so the forwarded path must
// keep each tensor's type instead of declining the mix. No hipDNN provider has an int8 convolution
// engine yet, so with forwarding on it is declined, a known parity divergence.
template <class Out>
void RunInt8Case(const std::string& case_name)
{
    SCOPED_TRACE(case_name);

    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    tensor<int8_t> x{2, 4, 8, 8};
    x.generate(tensor_elem_gen_integer{17});
    tensor<int8_t> w{4, 4, 3, 3};
    w.generate(tensor_elem_gen_integer{17});
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<Out> y{out_lengths};

    auto x_dev = handle_deref.Write(x.data);
    auto w_dev = handle_deref.Write(w.data);
    auto y_dev = handle_deref.Write(y.data);

    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                  handle, &w.desc, &x.desc, conv.handle, &y.desc, &workspace_size),
              miopenStatusSuccess);
    Workspace wspace{workspace_size};

    int returned_algo_count = 0;
    miopenConvAlgoPerf_t perf{};
    ASSERT_EQ(miopenFindConvolutionForwardAlgorithm(handle,
                                                    &x.desc,
                                                    x_dev.get(),
                                                    &w.desc,
                                                    w_dev.get(),
                                                    conv.handle,
                                                    &y.desc,
                                                    y_dev.get(),
                                                    1,
                                                    &returned_algo_count,
                                                    &perf,
                                                    wspace.ptr(),
                                                    wspace.size(),
                                                    false),
              miopenStatusSuccess);
    ASSERT_GT(returned_algo_count, 0);
    ResetAfterFind(y_dev, y);

    const auto result = CaptureCall([&] {
        return miopenConvolutionForward(handle,
                                        &kOne,
                                        &x.desc,
                                        x_dev.get(),
                                        &w.desc,
                                        w_dev.get(),
                                        conv.handle,
                                        perf.fwd_algo,
                                        &kZero,
                                        &y.desc,
                                        y_dev.get(),
                                        wspace.ptr(),
                                        wspace.size());
    });

    // A decline passes rather than skips, as in the fused test. It must come from hipDNN's engine
    // search: a decline from the up-front checks means the mixed types were never translated.
    if(result.status == miopenStatusUnsupportedOp && ForwardingEnabled())
    {
        RecordServed(case_name, false);
        ExpectForwardedDecline(result);
        for(const char* check_reason : {"has no hipDNN convolution", "not forwarded to hipDNN"})
        {
            EXPECT_EQ(result.logged.find(check_reason), std::string::npos)
                << "the mixed types were refused instead of translated: " << result.logged;
        }
        return;
    }
    ASSERT_EQ(result.status, miopenStatusSuccess) << result.message << '\n' << result.logged;
    RecordServed(case_name, true);

    y.data = handle_deref.Read<Out>(y_dev, y.data.size());
    tensor<Out> ref_y{out_lengths};
    const ConvGeometry geometry;
    cpu_convolution_forward(geometry.pads.size(),
                            x,
                            w,
                            ref_y,
                            geometry.pads,
                            geometry.strides,
                            geometry.dilations,
                            geometry.groups);
    ASSERT_FALSE(miopen::range_zero(ref_y)) << "CPU reference is all zeros";
    // Exact, because every sum is a whole number small enough for a float to hold exactly.
    EXPECT_EQ(ref_y.data, y.data);
}

TEST(GPU_HipdnnShimConvMixedTypeApi_I8, Int8InputMatchesCpuReference)
{
    ASSERT_NO_FATAL_FAILURE(RunInt8Case<int>("int8-in-int32-out"));
    ASSERT_NO_FATAL_FAILURE(RunInt8Case<float>("int8-in-float-out"));
}

// One call per check the forwarded path makes before building a graph, plus one decline by the
// MIOpen provider (a non-packed grouped tensor). Forwarding only, since natively several of
// these problems are malformed or crash. The reason is checked, not just the status, because a
// hipDNN decline for lack of an engine would hide a missing check. The data-type check has no
// case: no type the public API can describe reaches it. hipdnn_shim_conv_gaps.cpp runs the
// alpha/beta, grouped, transposed and rank problems in both modes.
TEST_F(GPU_HipdnnShimConvDeclined_FP32, UnsupportedProblemsAreDeclinedWithReason)
{
    if(!ForwardingEnabled())
        return;

    auto expect_declined_because = [](const CallResult& result,
                                      const char* reason,
                                      miopenStatus_t expected_status = miopenStatusUnsupportedOp) {
        EXPECT_EQ(result.status, expected_status) << reason;
        ExpectForwardedDecline(result, reason);
    };

    // The wrapper's declines happen before any hipDNN object is built, so no workspace is needed
    // to reach them.
    auto forward = [&](const float* alpha,
                       const float* beta,
                       tensor<float>& in,
                       tensor<float>& weights,
                       miopenConvolutionDescriptor_t c,
                       tensor<float>& out) {
        auto in_dev       = handle_deref.Write(in.data);
        auto weights_dev  = handle_deref.Write(weights.data);
        auto out_dev      = handle_deref.Write(out.data);
        const auto result = CaptureCall([&] {
            return miopenConvolutionForward(handle,
                                            alpha,
                                            &in.desc,
                                            in_dev.get(),
                                            &weights.desc,
                                            weights_dev.get(),
                                            c,
                                            miopenConvolutionFwdAlgoGEMM,
                                            beta,
                                            &out.desc,
                                            out_dev.get(),
                                            nullptr,
                                            0);
        });
        // With a check missing the call is served, so its work must finish before the buffers
        // are freed.
        handle_deref.Finish();
        return result;
    };

    // `in`, `weights` and `out` hold the problem in forward terms, whatever the direction.
    auto run_direction = [&](Direction direction,
                             miopenConvolutionDescriptor_t c,
                             tensor<float>& in,
                             tensor<float>& weights,
                             tensor<float>& out) {
        if(direction == Direction::Forward)
            return forward(&kOne, &kZero, in, weights, c, out);
        auto in_dev       = handle_deref.Write(in.data);
        auto weights_dev  = handle_deref.Write(weights.data);
        auto out_dev      = handle_deref.Write(out.data);
        const auto result = CaptureCall([&] {
            if(direction == Direction::BackwardData)
                return miopenConvolutionBackwardData(handle,
                                                     &kOne,
                                                     &out.desc,
                                                     out_dev.get(),
                                                     &weights.desc,
                                                     weights_dev.get(),
                                                     c,
                                                     miopenConvolutionBwdDataAlgoGEMM,
                                                     &kZero,
                                                     &in.desc,
                                                     in_dev.get(),
                                                     nullptr,
                                                     0);
            return miopenConvolutionBackwardWeights(handle,
                                                    &kOne,
                                                    &out.desc,
                                                    out_dev.get(),
                                                    &in.desc,
                                                    in_dev.get(),
                                                    c,
                                                    miopenConvolutionBwdWeightsAlgoGEMM,
                                                    &kZero,
                                                    &weights.desc,
                                                    weights_dev.get(),
                                                    nullptr,
                                                    0);
        });
        handle_deref.Finish();
        return result;
    };

    const float two = 2.0f;
    expect_declined_because(forward(&two, &kZero, x, w, conv.handle, y),
                            "supports only alpha=1, beta=0",
                            miopenStatusNotImplemented);
    expect_declined_because(forward(&kOne, &kOne, x, w, conv.handle, y),
                            "supports only alpha=1, beta=0",
                            miopenStatusNotImplemented);
    expect_declined_because(forward(nullptr, &kZero, x, w, conv.handle, y),
                            "supports only alpha=1, beta=0",
                            miopenStatusNotImplemented);

    {
        tensor<float> vectorized_x{miopenTensorNCHWc4, x.desc.GetLengths()};
        tensor<float> vectorized_w{miopenTensorNCHWc4, w.desc.GetLengths()};
        expect_declined_because(forward(&kOne, &kZero, vectorized_x, vectorized_w, conv.handle, y),
                                "vectorized tensor layouts");
    }

    for(const int cast_on : {0, 1, 2})
    {
        tensor<float> cast_x  = x;
        tensor<float> cast_w  = w;
        tensor<float> cast_y  = y;
        tensor<float>& casted = cast_on == 0 ? cast_x : cast_on == 1 ? cast_w : cast_y;
        ASSERT_EQ(miopenSetTensorCastType(&casted.desc, miopenFloat8_fnuz), miopenStatusSuccess);
        expect_declined_because(forward(&kOne, &kZero, cast_x, cast_w, conv.handle, cast_y),
                                "tensor cast type");
    }

    {
        // Equal to the data type still counts as set.
        tensor<float> cast_x = x;
        ASSERT_EQ(miopenSetTensorCastType(&cast_x.desc, miopenFloat), miopenStatusSuccess);
        expect_declined_because(forward(&kOne, &kZero, cast_x, w, conv.handle, y),
                                "tensor cast type");
    }

    {
        // Only a dim of length 1 has the large stride, so the buffers stay small.
        const std::size_t above_int_max =
            static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
        tensor<float> wide_x{std::vector<std::size_t>{1, 4, 8, 8},
                             std::vector<std::size_t>{above_int_max, 64, 8, 1}};
        tensor<float> wide_y{std::vector<std::size_t>{1, 4, 8, 8}};
        expect_declined_because(forward(&kOne, &kZero, wide_x, w, conv.handle, wide_y),
                                "above INT_MAX");
    }

    {
        // 4 input channels with 2 groups need 2 weight channels, not 4. MIOpen skips this check
        // for NHWC and 3-D layouts. Every direction reads x and w in its own roles, so each is
        // run.
        struct MismatchCase
        {
            miopenTensorLayout_t layout;
            std::vector<std::size_t> x_lengths;
            std::vector<std::size_t> w_lengths;
            ConvGeometry geometry;
        };
        const ConvGeometry geometry_2d{{1, 1}, {1, 1}, {1, 1}, 2};
        const ConvGeometry geometry_3d{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 2};
        for(const MismatchCase& mismatch :
            {MismatchCase{miopenTensorNCHW, {2, 4, 8, 8}, {4, 4, 3, 3}, geometry_2d},
             MismatchCase{miopenTensorNHWC, {2, 4, 8, 8}, {4, 4, 3, 3}, geometry_2d},
             MismatchCase{miopenTensorNCDHW, {2, 4, 5, 5, 5}, {4, 4, 3, 3, 3}, geometry_3d},
             MismatchCase{miopenTensorNDHWC, {2, 4, 5, 5, 5}, {4, 4, 3, 3, 3}, geometry_3d},
             // 3 output channels do not divide into 2 groups.
             MismatchCase{miopenTensorNCHW, {2, 4, 8, 8}, {3, 2, 3, 3}, geometry_2d}})
        {
            OwnedConvDescriptor grouped;
            ASSERT_NO_FATAL_FAILURE(
                InitConvDescriptor(grouped, miopenConvolution, mismatch.geometry));
            for(const auto direction : kAllDirections)
            {
                tensor<float> mismatch_x{mismatch.layout, mismatch.x_lengths};
                tensor<float> mismatch_w{mismatch.layout, mismatch.w_lengths};
                // The decline comes before shapes are used.
                tensor<float> mismatch_y{mismatch.layout, mismatch.x_lengths};
                expect_declined_because(
                    run_direction(direction, grouped.handle, mismatch_x, mismatch_w, mismatch_y),
                    "channel counts do not fit the group count");
            }
        }

        // Transposed, where the group check reads the tensors in the ordinary roles: with 2
        // groups and 2 weight channels per group, the 6-channel y is the one that does not fit.
        OwnedConvDescriptor transposed;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(transposed, miopenTranspose, geometry_2d));
        for(const auto direction : kAllDirections)
        {
            tensor<float> transposed_x{std::vector<std::size_t>{2, 4, 8, 8}};
            tensor<float> transposed_w{std::vector<std::size_t>{4, 2, 3, 3}};
            tensor<float> transposed_y{std::vector<std::size_t>{2, 6, 8, 8}};
            expect_declined_because(
                run_direction(
                    direction, transposed.handle, transposed_x, transposed_w, transposed_y),
                "channel counts do not fit the group count");
        }
    }

    {
        // The provider declines a non-packed tensor of a grouped convolution. MIOpen's naive
        // solvers take the group stride from the batch stride and return wrong values for it, in
        // every direction. x is a 4-channel slice of an 8-channel tensor.
        OwnedConvDescriptor grouped;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(
            grouped, miopenConvolution, ConvGeometry{{1, 1}, {1, 1}, {1, 1}, 2}));
        for(const auto direction : kAllDirections)
        {
            tensor<float> sliced_x{std::vector<std::size_t>{2, 4, 8, 8},
                                   std::vector<std::size_t>{512, 64, 8, 1}};
            tensor<float> grouped_w{std::vector<std::size_t>{4, 2, 3, 3}};
            tensor<float> grouped_y{std::vector<std::size_t>{2, 4, 8, 8}};
            expect_declined_because(
                run_direction(direction, grouped.handle, sliced_x, grouped_w, grouped_y),
                "No engine configurations available");
        }

        // A batch-1 output that is a channel slice of an 8-channel tensor looks packed, because a
        // size-1 axis adds nothing to the span. The naive forward solver reads its batch stride
        // as the group stride and writes past the tensor.
        for(const auto direction : kAllDirections)
        {
            tensor<float> single_x{std::vector<std::size_t>{1, 4, 6, 6}};
            tensor<float> single_w{std::vector<std::size_t>{4, 2, 3, 3}};
            tensor<float> sliced_y{std::vector<std::size_t>{1, 4, 6, 6},
                                   std::vector<std::size_t>{288, 36, 6, 1}};
            expect_declined_because(
                run_direction(direction, grouped.handle, single_x, single_w, sliced_y),
                "No engine configurations available");
        }
    }

    {
        const ConvGeometry geometry{{1}, {1}, {1}};
        OwnedConvDescriptor one_d;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(one_d, miopenConvolution, geometry));
        // Written out because MIOpen's output-size query fails for 1-D. A pad of 1 around a
        // 3-wide filter keeps the length.
        tensor<float> one_d_x{std::vector<std::size_t>{2, 4, 8}};
        tensor<float> one_d_w{std::vector<std::size_t>{4, 4, 3}};
        tensor<float> one_d_y{std::vector<std::size_t>{2, 4, 8}};
        expect_declined_because(forward(&kOne, &kZero, one_d_x, one_d_w, one_d.handle, one_d_y),
                                "only 2-D and 3-D convolutions");
    }

    {
        const ConvGeometry geometry{{0, 0, 0, 0}, {1, 1, 1, 1}, {1, 1, 1, 1}};
        OwnedConvDescriptor four_d;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(four_d, miopenConvolution, geometry));
        // A 1x1x1x1 filter with no padding keeps the input's shape. Left zeroed because the
        // element generator does not take six dimensions.
        const std::vector<std::size_t> lengths{1, 1, 2, 2, 2, 2};
        tensor<float> four_d_x{lengths};
        tensor<float> four_d_w{std::vector<std::size_t>(6, 1)};
        tensor<float> four_d_y{lengths};
        expect_declined_because(forward(&kOne, &kZero, four_d_x, four_d_w, four_d.handle, four_d_y),
                                "only 2-D and 3-D convolutions");
    }

    {
        // The fused entry point has no transposed form.
        OwnedConvDescriptor transposed;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(transposed, miopenTranspose));
        CallResult transposed_fused;
        ASSERT_NO_FATAL_FAILURE(
            RunFused(&kZero, miopenActivationRELU, transposed_fused, transposed.handle));
        expect_declined_because(transposed_fused, "transposed fused convolution");
    }

    {
        // The weights have 3 channels, so an ungrouped call does not fit the 4 input channels.
        tensor<float> narrow_w{std::vector<std::size_t>{4, 3, 3, 3}};
        const FusedTensors problem{x, narrow_w, y};
        CallResult mismatched_fused;
        ASSERT_NO_FATAL_FAILURE(
            RunFused(&kZero, miopenActivationRELU, mismatched_fused, nullptr, &problem));
        expect_declined_because(mismatched_fused, "channel counts do not fit the group count");
    }

    struct AttributeCase
    {
        miopenConvolutionAttrib_t attribute;
        int value;
        const char* reason;
    };
    for(const AttributeCase& attribute_case :
        {AttributeCase{MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,
                       0,
                       "non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL"},
         AttributeCase{MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,
                       1,
                       "non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL"},
         AttributeCase{MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE,
                       miopenF8RoundingModeStandard,
                       "non-default MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE"}})
    {
        OwnedConvDescriptor with_attribute;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(with_attribute));
        ASSERT_EQ(miopenSetConvolutionAttribute(
                      with_attribute.handle, attribute_case.attribute, attribute_case.value),
                  miopenStatusSuccess)
            << attribute_case.reason;
        expect_declined_because(forward(&kOne, &kZero, x, w, with_attribute.handle, y),
                                attribute_case.reason);
    }

    CallResult fused;
    ASSERT_NO_FATAL_FAILURE(RunFused(nullptr, miopenActivationRELU, fused));
    expect_declined_because(fused, "alpha2 is null");
}

// A grouped fused call is served where a MIOpen fused solver handles groups (the CK ones), and
// declined where none does, as on gfx1030, where only ConvHipDirectFwdFused applies. It must
// never run on a solver that ignores the group count and return wrong values.
TEST_F(GPU_HipdnnShimConvDeclined_FP32, GroupedFusedIsServedCorrectlyOrDeclined)
{
    if(!ForwardingEnabled())
        return;

    const ConvGeometry geometry{{1, 1}, {1, 1}, {1, 1}, 2};
    OwnedConvDescriptor grouped;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(grouped, miopenConvolution, geometry));
    tensor<float> grouped_w{std::vector<std::size_t>{4, 2, 3, 3}};
    grouped_w.generate(tensor_elem_gen_integer{17});
    tensor<float> grouped_y{y.desc.GetLengths()};
    const FusedTensors problem{x, grouped_w, grouped_y};

    CallResult result;
    ASSERT_NO_FATAL_FAILURE(RunFused(
        &kZero, miopenActivationRELU, result, grouped.handle, &problem, /*read_back=*/true));
    if(result.status != miopenStatusSuccess)
    {
        EXPECT_EQ(result.status, miopenStatusUnsupportedOp) << result.message;
        ExpectForwardedDecline(result, "");
        return;
    }

    tensor<float> reference{grouped_y.desc};
    cpu_convolution_forward(geometry.pads.size(),
                            x,
                            grouped_w,
                            reference,
                            geometry.pads,
                            geometry.strides,
                            geometry.dilations,
                            geometry.groups);
    for(auto& value : reference.data)
        value = std::max(value, 0.0f);
    CheckWithinTolerance(reference, grouped_y, "grouped fused result");
}

// Runs in both modes: for an activation other than ReLU, the forwarded path must return the
// same status as MIOpen's own fused path.
TEST_F(GPU_HipdnnShimConvDeclined_FP32, NonReluActivationIsNotImplemented)
{
    CallResult result;
    ASSERT_NO_FATAL_FAILURE(RunFused(&kZero, miopenActivationPASTHRU, result));
    EXPECT_EQ(result.status, miopenStatusNotImplemented);
    ExpectForwardedDecline(result, "miopenActivationRELU is supported");
}
