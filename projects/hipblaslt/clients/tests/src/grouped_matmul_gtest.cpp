// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Grouped GEMM through hipblasLtMatmul (HIPBLASLT_BATCH_MODE_GROUPED layouts).

#include "scoped_env.hpp"

#include <gtest/gtest.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

extern "C" bool hipblaslt_grouped_launch_for_test(void* handle,
                                                  void* matmulDesc,
                                                  bool* nativeKernel,
                                                  int*  gemmKernels);

namespace
{
    struct GroupShape
    {
        int64_t m;
        int64_t n;
        int64_t k;
    };

    enum class Scalars
    {
        Host,
        DeviceShared,
        DevicePerGroup
    };

    struct Case
    {
        hipDataType             type = HIP_R_16F;
        hipblasOperation_t      opA  = HIPBLAS_OP_N;
        hipblasOperation_t      opB  = HIPBLAS_OP_N;
        std::vector<GroupShape> groups;
        int32_t                 width = HIPBLASLT_INTEGER_WIDTH_32;
        // D/C rows and the M side of A use the scalar ROWS/COLS attribute (all groups share m),
        // and every ld array is null with the scalar LD left at 0 (packed).
        bool fixedM = false;
        // D/C cols and the N side of B use the scalar ROWS/COLS attribute (all groups share n).
        bool fixedN = false;
        // The K side of A and B uses the scalar ROWS/COLS attribute (all groups share k).
        bool    fixedK        = false;
        Scalars scalars       = Scalars::Host;
        bool    totalColsHint = false;
        bool    totalRowsHint = false;
        // Also set the average rows and cols hints.
        bool averageHints = false;
        // Further calls, one per entry, with these shapes (each no larger than in groups);
        // needs !fixedM and !fixedN.
        std::vector<std::vector<GroupShape>> reruns;
        // Before each further call, set {FAST_ACCUM, uniform summation order}; one per rerun.
        std::vector<std::pair<int8_t, int32_t>> rerunSettings;
        // Before each further call, leave an error the caller has not read, which the call
        // must neither fail on nor clear.
        bool callerErrorPending = false;
        // The size, pointer and device scalar arrays start two bytes past a 4-byte boundary.
        bool misaligned = false;
        // D's uniform leading dimension, with its ld array null; needs fixedN with N = 1, so
        // only D's first column is stored.
        int64_t uniformLdD = 0;
        // On gfx942 and gfx950, run the first heuristic candidate that reads native
        // arguments, which must exist; on gfx950, where every grouped kernel reads them, the
        // first candidate. A device library built from all the logic files must have
        // candidates; a filtered one may have none, and then the test skips.
        bool nativeCandidate = false;
        // Then capture three calls on the descriptor, stream and workspace, each with its own
        // D and alpha: one as above, one with misaligned arrays, which packs records, and
        // one as above again. Replay them and check each D. Needs host scalars.
        bool replayMixedPaths = false;
    };

    constexpr size_t kWorkspace = size_t{64} << 20;

    // Built from all the logic files, not a filtered or custom set.
#ifdef HIPBLASLT_TEST_FULL_DEVICE_LIBRARY
    constexpr bool kFullDeviceLibrary = true;
#else
    constexpr bool kFullDeviceLibrary = false;
#endif

    float toFloat(hipDataType type, uint16_t v)
    {
        if(type == HIP_R_16F)
        {
            __half h;
            memcpy(&h, &v, sizeof(v));
            return __half2float(h);
        }
        hip_bfloat16 b;
        memcpy(&b, &v, sizeof(v));
        return static_cast<float>(b);
    }

    uint16_t fromFloat(hipDataType type, float f)
    {
        uint16_t v;
        if(type == HIP_R_16F)
        {
            __half h = __float2half(f);
            memcpy(&v, &h, sizeof(v));
        }
        else
        {
            hip_bfloat16 b(f);
            memcpy(&v, &b, sizeof(v));
        }
        return v;
    }

    template <typename T>
    void* upload(const std::vector<T>& host)
    {
        void* dev = nullptr;
        EXPECT_EQ(hipMalloc(&dev, std::max<size_t>(host.size() * sizeof(T), 1)), hipSuccess);
        if(!host.empty())
            EXPECT_EQ(hipMemcpy(dev, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
                      hipSuccess);
        return dev;
    }

    void* uploadDims(const std::vector<int64_t>& v, int32_t width)
    {
        if(width == HIPBLASLT_INTEGER_WIDTH_64)
            return upload(v);
        std::vector<int32_t> narrow(v.begin(), v.end());
        return upload(narrow);
    }

    // A NaN in both FP16 and BF16, which no call in these tests computes.
    constexpr uint16_t kUnwritten = 0x7FFF;

    // One grouped matrix: per-group shape and ld, packed into one buffer.
    struct GroupedMatrix
    {
        std::vector<int64_t> rows, cols, ld;
        // Columns allocated per group; cols may shrink after init.
        std::vector<int64_t> allocCols;
        std::vector<size_t> offset;
        std::vector<uint16_t> hostData;
        // Device copy of hostData, with the same layout. This is what hipBLASLt reads and writes.
        void* deviceData = nullptr;
        // Host vector of device addresses: ptrs[g] = deviceData + offset[g].
        std::vector<void*> ptrs;
        // Device copy of ptrs. Grouped hipblasLtMatmul takes this as the A/B/C/D argument.
        void* ptrArray = nullptr;

        void init(const std::vector<int64_t>& r,
                  const std::vector<int64_t>& c,
                  bool                        packed,
                  hipDataType                 type,
                  std::mt19937&               rng)
        {
            rows      = r;
            cols      = c;
            allocCols = c;
            ld.resize(r.size());
            offset.resize(r.size());
            size_t total = 0;
            for(size_t g = 0; g < r.size(); g++)
            {
                ld[g]     = std::max<int64_t>(r[g], 1) + (packed ? 0 : int64_t(g % 3));
                offset[g] = total;
                total += size_t(ld[g]) * size_t(c[g]);
            }
            std::uniform_int_distribution<int> dist(-1, 1);
            hostData.resize(std::max<size_t>(total, 1));
            for(auto& v : hostData)
                v = fromFloat(type, float(dist(rng)));
            deviceData = upload(hostData);
            ptrs.resize(r.size());
            for(size_t g = 0; g < r.size(); g++)
                ptrs[g] = static_cast<uint16_t*>(deviceData) + offset[g];
            ptrArray = upload(ptrs);
        }

        float at(hipDataType type, size_t g, int64_t i, int64_t j) const
        {
            return toFloat(type, hostData[offset[g] + size_t(j * ld[g] + i)]);
        }

        // Fills the device copy with kUnwritten, so a launch's output holds only what that
        // launch wrote, not what an earlier one did.
        void resetToUnwritten()
        {
            EXPECT_EQ(hipMemsetD16(deviceData, kUnwritten, hostData.size()), hipSuccess);
        }

        // Every element of out (a device copy of the matrix) outside the first r[g] rows of
        // the first c[g] columns of each group, ld padding and earlier, larger shapes
        // included, still holds kUnwritten.
        void expectWrittenOnlyInside(const std::vector<uint16_t>& out,
                                     const std::vector<int64_t>&  r,
                                     const std::vector<int64_t>&  c) const
        {
            int written = 0;
            for(size_t g = 0; g < r.size(); g++)
                for(int64_t j = 0; j < allocCols[g]; j++)
                    for(int64_t i = 0; i < ld[g]; i++)
                    {
                        size_t e = offset[g] + size_t(j * ld[g] + i);
                        if((i >= r[g] || j >= c[g]) && out[e] != kUnwritten && written++ < 5)
                            ADD_FAILURE() << "group " << g << ": (" << i << "," << j
                                          << ") outside the output was written";
                    }
            EXPECT_EQ(written, 0);
        }

        GroupedMatrix()                                = default;
        GroupedMatrix(const GroupedMatrix&)            = delete;
        GroupedMatrix& operator=(const GroupedMatrix&) = delete;
        ~GroupedMatrix()
        {
            static_cast<void>(hipFree(deviceData));
            static_cast<void>(hipFree(ptrArray));
        }
    };

    enum class MXScaleType
    {
        UE8M0,
        UE4M3,
        UE5M3,
    };

    // K elements per scale and the scale element format of an MX scale mode.
    struct MXScaleMode
    {
        int64_t     block;
        MXScaleType type;
    };

    MXScaleMode mxScaleMode(hipblasLtMatmulMatrixScale_t mode)
    {
        switch(mode)
        {
        case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT:
            return {16, MXScaleType::UE8M0};
        case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3:
            return {16, MXScaleType::UE4M3};
        case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT:
            return {32, MXScaleType::UE4M3};
        case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT:
            return {16, MXScaleType::UE5M3};
        case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT:
            return {32, MXScaleType::UE5M3};
        default:
            return {32, MXScaleType::UE8M0};
        }
    }

    // Scale code of 2^e for e in -1..1.
    uint8_t mxScaleCode(MXScaleType type, int e)
    {
        switch(type)
        {
        case MXScaleType::UE4M3:
            return uint8_t((7 + e) << 3);
        case MXScaleType::UE5M3:
            return uint8_t((15 + e) << 3);
        default:
            return uint8_t(127 + e);
        }
    }

    int64_t roundUp(int64_t v, int64_t multiple)
    {
        return (v + multiple - 1) / multiple * multiple;
    }

    // FP8 E4M3 or FP4 E2M1 code of v, which must be 0, +-0.5, +-1 or +-2.
    uint8_t mxCode(hipDataType type, float v)
    {
        float a = std::fabs(v);
        if(type == HIP_R_8F_E4M3)
        {
            uint8_t mag = a == 0.f ? 0x00 : a == 0.5f ? 0x30 : a == 1.f ? 0x38 : 0x40;
            return mag | (v < 0 ? 0x80 : 0);
        }
        uint8_t mag = a == 0.f ? 0x0 : a == 0.5f ? 0x1 : a == 1.f ? 0x2 : 0x4;
        return mag | (v < 0 ? 0x8 : 0);
    }

    // Padding of the MX scale tensors on this device: K blocks to a multiple of
    // kBlockMultiple and the free dimension to a multiple of freeMultiple.
    struct MXPadding
    {
        int64_t kBlockMultiple;
        int64_t freeMultiple;
    };

    // MX kernels carry the A scale type in their name (_MXAE8B32 for MXFP8, _MXA32 for MXFP4);
    // other kernels only have _MX-prefixed tuning tags.
    bool isMXKernel(const std::string& name)
    {
        return name.find("_MXA") != std::string::npos;
    }

    bool onArch(const char* arch)
    {
        int             device = 0;
        hipDeviceProp_t prop;
        EXPECT_EQ(hipGetDevice(&device), hipSuccess);
        EXPECT_EQ(hipGetDeviceProperties(&prop, device), hipSuccess);
        return std::string(prop.gcnArchName).find(arch) != std::string::npos;
    }

    MXPadding mxPadding(int64_t block)
    {
        if(onArch("gfx950"))
            return {8, 32};
        return {128 / block, 1};
    }

    int kernelNodes(hipGraph_t graph)
    {
        size_t count = 0;
        EXPECT_EQ(hipGraphGetNodes(graph, nullptr, &count), hipSuccess);
        std::vector<hipGraphNode_t> nodes(count);
        EXPECT_EQ(hipGraphGetNodes(graph, nodes.data(), &count), hipSuccess);
        int kernels = 0;
        for(hipGraphNode_t node : nodes)
        {
            hipGraphNodeType type = hipGraphNodeTypeEmpty;
            EXPECT_EQ(hipGraphNodeGetType(node, &type), hipSuccess);
            kernels += type == hipGraphNodeTypeKernel;
        }
        return kernels;
    }

    // The kernels call launches on stream, from a capture of it: the call does not run.
    template <typename Call>
    int capturedKernels(hipStream_t stream, Call call)
    {
        if(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) != hipSuccess)
        {
            ADD_FAILURE() << "hipStreamBeginCapture failed";
            return -1;
        }
        const hipblasStatus_t status = call();
        hipGraph_t            graph  = nullptr;
        EXPECT_EQ(hipStreamEndCapture(stream, &graph), hipSuccess);
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        if(graph == nullptr)
            return -1;
        const int kernels = kernelNodes(graph);
        static_cast<void>(hipGraphDestroy(graph));
        return kernels;
    }

    bool nativeArgsOn()
    {
        const char* env = std::getenv("HIPBLASLT_GROUPED_NATIVE_ARGS");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }

    // Whether the launch an earlier call built into desc is one GEMM kernel that declares
    // native arguments. gemmKernels is the GEMM's kernel count.
    bool gemmReadsNativeArgs(hipblasLtHandle_t handle, hipblasLtMatmulDesc_t desc, int& gemmKernels)
    {
        bool nativeKernel = false;
        gemmKernels       = 0;
        EXPECT_TRUE(hipblaslt_grouped_launch_for_test(handle, desc, &nativeKernel, &gemmKernels));
        return nativeKernel && gemmKernels == 1;
    }

    // A grouped call runs the GEMM kernel alone from native arguments when the kernel
    // declares them and runs alone, and the arguments can be encoded; otherwise a kernel packs
    // records before the GEMM's kernels. call must reuse the launch an earlier call on stream
    // built into desc, so that only the launch is captured.
    template <typename Call>
    void expectLaunchPath(hipblasLtHandle_t     handle,
                          hipblasLtMatmulDesc_t desc,
                          hipStream_t           stream,
                          bool                  encodable,
                          Call                  call)
    {
        int        gemmKernels = 0;
        const bool native
            = gemmReadsNativeArgs(handle, desc, gemmKernels) && encodable && nativeArgsOn();
        const int kernels = capturedKernels(stream, call);
        if(native)
            EXPECT_EQ(kernels, 1) << "the GEMM did not run from native arguments";
        else
            EXPECT_EQ(kernels, gemmKernels + 1) << "the call did not pack records first";
    }

    // gfx950 kernel layout (DGen::preSwizzleScalesGFX950) of a row-major rows x cols scale
    // tensor, with rows a multiple of 32 and cols a multiple of 8.
    std::vector<uint8_t> swizzleScalesGFX950(const uint8_t* natural, int64_t rows, int64_t cols)
    {
        std::vector<uint8_t> out(size_t(rows * cols));
        for(int64_t r = 0; r < rows; r++)
            for(int64_t c = 0; c < cols; c++)
            {
                int64_t d0 = r / 32, d1 = r / 16 % 2, d2 = r % 16;
                int64_t d3 = c / 8, d4 = c / 4 % 2, d5 = c % 4;
                size_t  dst = size_t(((((d0 * (cols / 8) + d3) * 4 + d5) * 16 + d2) * 2 + d4) * 2 + d1);
                out[dst]    = natural[r * cols + c];
            }
        return out;
    }

    // One grouped MX operand stored K x free per group (A with OP_T, B with OP_N), packed,
    // with a scale for every block of K values. The device scales are pre-swizzled for the
    // BLK32_UE8M0_32_8_EXT mode.
    struct MXOperand
    {
        std::vector<int64_t> k, free;
        int64_t              block = 32;
        // Element offset of each group in values and in the device data.
        std::vector<size_t> offset;
        // Unscaled value of every element, column-major per group.
        std::vector<float> values;
        // Rows (padded K blocks) of each group's scale tensor and its offset in scaleExp.
        std::vector<int64_t> scaleLd;
        std::vector<size_t>  scaleOffset;
        // Every scale is 2^scaleExp; the padding stays 2^0.
        std::vector<int8_t>  scaleExp;
        void*                deviceData   = nullptr;
        void*                deviceScales = nullptr;
        // Device arrays of per-group pointers into deviceData and deviceScales.
        void* ptrArray      = nullptr;
        void* scalePtrArray = nullptr;

        void init(const std::vector<int64_t>& kIn,
                  const std::vector<int64_t>& freeIn,
                  hipDataType                 type,
                  MXScaleMode                 scale,
                  MXPadding                   pad,
                  bool                        preSwizzled,
                  std::mt19937&               rng)
        {
            k                   = kIn;
            free                = freeIn;
            block               = scale.block;
            const size_t groups = k.size();
            offset.resize(groups);
            scaleLd.resize(groups);
            scaleOffset.resize(groups);
            size_t total = 0, scaleTotal = 0;
            for(size_t g = 0; g < groups; g++)
            {
                offset[g] = total;
                total += size_t(k[g] * free[g]);
                scaleLd[g]     = roundUp(k[g] / block, pad.kBlockMultiple);
                scaleOffset[g] = scaleTotal;
                scaleTotal += size_t(scaleLd[g] * roundUp(free[g], pad.freeMultiple));
            }

            const float                        choices[] = {-2.f, -1.f, -0.5f, 0.f, 0.5f, 1.f, 2.f};
            std::uniform_int_distribution<int> pick(0, 6);
            values.resize(total);
            for(auto& v : values)
                v = choices[pick(rng)];
            // Scales of 0.5, 1 and 2.
            std::uniform_int_distribution<int> exponent(-1, 1);
            scaleExp.assign(std::max<size_t>(scaleTotal, 1), 0);
            for(size_t g = 0; g < groups; g++)
                for(int64_t i = 0; i < free[g]; i++)
                    for(int64_t b = 0; b < k[g] / block; b++)
                        scaleExp[scaleOffset[g] + size_t(i * scaleLd[g] + b)]
                            = int8_t(exponent(rng));
            std::vector<uint8_t> scales(scaleExp.size());
            for(size_t s = 0; s < scales.size(); s++)
                scales[s] = mxScaleCode(scale.type, scaleExp[s]);

            const bool           fp4 = type == HIP_R_4F_E2M1;
            std::vector<uint8_t> bytes(std::max<size_t>(fp4 ? total / 2 : total, 1), 0);
            for(size_t e = 0; e < total; e++)
            {
                uint8_t code = mxCode(type, values[e]);
                if(!fp4)
                    bytes[e] = code;
                else
                    bytes[e / 2] |= e % 2 ? uint8_t(code << 4) : code;
            }
            std::vector<uint8_t> deviceLayout = scales;
            if(preSwizzled)
                for(size_t g = 0; g < groups; g++)
                {
                    auto swizzled = swizzleScalesGFX950(
                        &scales[scaleOffset[g]], roundUp(free[g], pad.freeMultiple), scaleLd[g]);
                    std::copy(swizzled.begin(),
                              swizzled.end(),
                              deviceLayout.begin() + std::ptrdiff_t(scaleOffset[g]));
                }
            deviceData   = upload(bytes);
            deviceScales = upload(deviceLayout);
            std::vector<void*> ptrs(groups), scalePtrs(groups);
            for(size_t g = 0; g < groups; g++)
            {
                ptrs[g] = static_cast<uint8_t*>(deviceData) + (fp4 ? offset[g] / 2 : offset[g]);
                scalePtrs[g] = static_cast<uint8_t*>(deviceScales) + scaleOffset[g];
            }
            ptrArray      = upload(ptrs);
            scalePtrArray = upload(scalePtrs);
        }

        // Scaled value at reduction index p of free index i.
        float at(size_t g, int64_t p, int64_t i) const
        {
            float scale
                = std::ldexp(1.f, scaleExp[scaleOffset[g] + size_t(i * scaleLd[g] + p / block)]);
            return values[offset[g] + size_t(i * k[g] + p)] * scale;
        }

        MXOperand()                            = default;
        MXOperand(const MXOperand&)            = delete;
        MXOperand& operator=(const MXOperand&) = delete;
        ~MXOperand()
        {
            for(void* p : {deviceData, deviceScales, ptrArray, scalePtrArray})
                static_cast<void>(hipFree(p));
        }
    };

    // Runs f at scope exit, including the early returns of GTEST_SKIP and failed ASSERTs.
    template <typename F>
    struct ScopeExit
    {
        F f;
        ~ScopeExit()
        {
            f();
        }
    };
    template <typename F>
    ScopeExit(F) -> ScopeExit<F>;

    class GroupedMatmul : public ::testing::Test
    {
    protected:
        hipblasLtHandle_t  handle = nullptr;
        std::vector<void*> deviceAllocs;

        void SetUp() override
        {
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            for(void* p : deviceAllocs)
                static_cast<void>(hipFree(p));
            if(handle)
                hipblasLtDestroy(handle);
        }

        void* keep(void* p)
        {
            deviceAllocs.push_back(p);
            return p;
        }

        // Filled with ones, so a kernel that reads a grouped record past the last group gets
        // invalid pointers and faults, rather than finding zeros or a stale record left by an
        // earlier allocation at the same address.
        void* allocWorkspace()
        {
            void* ws = nullptr;
            EXPECT_EQ(hipMalloc(&ws, kWorkspace), hipSuccess);
            EXPECT_EQ(hipMemset(ws, 0xFF, kWorkspace), hipSuccess);
            return keep(ws);
        }

        // Two bytes into its allocation, so no element is 4-byte aligned.
        template <typename T>
        void* uploadMisaligned(const std::vector<T>& v)
        {
            std::vector<uint8_t> host(v.size() * sizeof(T) + 2);
            memcpy(host.data() + 2, v.data(), v.size() * sizeof(T));
            return static_cast<uint8_t*>(keep(upload(host))) + 2;
        }

        const void* dims(const std::vector<int64_t>& v, int32_t width, bool misaligned)
        {
            if(!misaligned)
                return keep(uploadDims(v, width));
            if(width == HIPBLASLT_INTEGER_WIDTH_64)
                return uploadMisaligned(v);
            return uploadMisaligned(std::vector<int32_t>(v.begin(), v.end()));
        }

        hipblasLtMatrixLayout_t makeLayout(hipDataType                 type,
                                           int                         groupCount,
                                           const std::vector<int64_t>* rows,
                                           const std::vector<int64_t>* cols,
                                           const std::vector<int64_t>* ld,
                                           int32_t                     width,
                                           uint64_t                    fixedRows  = 0,
                                           uint64_t                    fixedCols  = 0,
                                           bool                        misaligned = false)
        {
            const void*             r      = rows ? dims(*rows, width, misaligned) : nullptr;
            const void*             c      = cols ? dims(*cols, width, misaligned) : nullptr;
            const void*             l      = ld ? dims(*ld, width, misaligned) : nullptr;
            hipblasLtMatrixLayout_t layout = nullptr;
            EXPECT_EQ(hipblasLtGroupedMatrixLayoutCreate(&layout, type, groupCount, r, c, l),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          layout,
                          HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH,
                          &width,
                          sizeof(width)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          layout,
                          HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH,
                          &width,
                          sizeof(width)),
                      HIPBLAS_STATUS_SUCCESS);
            if(!rows)
                EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                              layout, HIPBLASLT_MATRIX_LAYOUT_ROWS, &fixedRows, sizeof(fixedRows)),
                          HIPBLAS_STATUS_SUCCESS);
            if(!cols)
                EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                              layout, HIPBLASLT_MATRIX_LAYOUT_COLS, &fixedCols, sizeof(fixedCols)),
                          HIPBLAS_STATUS_SUCCESS);
            return layout;
        }

        void run(const Case& tc)
        {
            const int    groups = int(tc.groups.size());
            std::mt19937 rng(1234 + groups);

            std::vector<int64_t> m, n, k;
            for(auto& s : tc.groups)
            {
                m.push_back(s.m);
                n.push_back(s.n);
                k.push_back(s.k);
            }
            const bool transA = tc.opA != HIPBLAS_OP_N;
            const bool transB = tc.opB != HIPBLAS_OP_N;

            // Buffers and leading dimensions fit the largest shapes of all calls.
            std::vector<int64_t> capM = m, capN = n, capK = k;
            for(const auto& shapes : tc.reruns)
                for(size_t g = 0; g < shapes.size(); g++)
                {
                    capM[g] = std::max(capM[g], shapes[g].m);
                    capN[g] = std::max(capN[g], shapes[g].n);
                    capK[g] = std::max(capK[g], shapes[g].k);
                }
            GroupedMatrix A, B, C, D;
            A.init(transA ? capK : capM, transA ? capM : capK, tc.fixedM, tc.type, rng);
            B.init(transB ? capN : capK, transB ? capK : capN, tc.fixedM, tc.type, rng);
            C.init(capM, capN, tc.fixedM, tc.type, rng);
            D.init(capM, capN, tc.fixedM, tc.type, rng);
            A.rows = transA ? k : m;
            A.cols = transA ? m : k;
            B.rows = transB ? n : k;
            B.cols = transB ? k : n;
            C.rows = D.rows = m;
            C.cols = D.cols = n;

            std::vector<float> alphas(groups), betas(groups);
            const float        alphaChoices[] = {1.f, 2.f, -1.f};
            const float        betaChoices[]  = {0.f, 1.f, -2.f};
            for(int g = 0; g < groups; g++)
            {
                bool perGroup = tc.scalars == Scalars::DevicePerGroup;
                alphas[g]     = perGroup ? alphaChoices[g % 3] : 2.f;
                betas[g]      = perGroup ? betaChoices[g % 3] : 1.f;
            }

            enum Dim
            {
                DimM,
                DimN,
                DimK
            };
            auto fixed = [&](Dim d) {
                return (d == DimM && tc.fixedM) || (d == DimN && tc.fixedN)
                       || (d == DimK && tc.fixedK);
            };
            auto layout = [&](const GroupedMatrix& x, Dim rowsDim, Dim colsDim, bool misaligned) {
                auto scalar = [&](Dim d) {
                    return fixed(d) ? uint64_t(d == DimM   ? m[0]
                                               : d == DimN ? n[0]
                                                           : k[0])
                                    : uint64_t(0);
                };
                return makeLayout(tc.type,
                                  groups,
                                  fixed(rowsDim) ? nullptr : &x.rows,
                                  fixed(colsDim) ? nullptr : &x.cols,
                                  tc.fixedM || (tc.uniformLdD && &x == &D) ? nullptr : &x.ld,
                                  tc.width,
                                  scalar(rowsDim),
                                  scalar(colsDim),
                                  misaligned);
            };
            auto layouts = [&](bool misaligned) {
                return std::array<hipblasLtMatrixLayout_t, 4>{
                    layout(A, transA ? DimK : DimM, transA ? DimM : DimK, misaligned),
                    layout(B, transB ? DimN : DimK, transB ? DimK : DimN, misaligned),
                    layout(C, DimM, DimN, misaligned),
                    layout(D, DimM, DimN, misaligned)};
            };
            const auto lays = layouts(tc.misaligned);
            const auto layA = lays[0], layB = lays[1], layC = lays[2], layD = lays[3];
            if(tc.uniformLdD)
                EXPECT_EQ(
                    hipblasLtMatrixLayoutSetAttribute(
                        layD, HIPBLASLT_MATRIX_LAYOUT_LD, &tc.uniformLdD, sizeof(tc.uniformLdD)),
                    HIPBLAS_STATUS_SUCCESS);

            hipblasLtMatmulDesc_t       desc   = nullptr;
            hipblasLtMatmulPreference_t pref   = nullptr;
            hipStream_t                 stream = nullptr;
            ScopeExit                   cleanup{[&] {
                if(stream)
                    static_cast<void>(hipStreamDestroy(stream));
                if(pref)
                    hipblasLtMatmulPreferenceDestroy(pref);
                if(desc)
                    hipblasLtMatmulDescDestroy(desc);
                for(auto l : lays)
                    hipblasLtMatrixLayoutDestroy(l);
            }};
            ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_TRANSA, &tc.opA, sizeof(tc.opA)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tc.opB, sizeof(tc.opB)),
                      HIPBLAS_STATUS_SUCCESS);

            const void* alphaArg = &alphas[0];
            const void* betaArg  = &betas[0];
            if(tc.scalars != Scalars::Host)
            {
                hipblasLtPointerMode_t mode = HIPBLASLT_POINTER_MODE_DEVICE;
                ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                              desc, HIPBLASLT_MATMUL_DESC_POINTER_MODE, &mode, sizeof(mode)),
                          HIPBLAS_STATUS_SUCCESS);
                float* dAlpha = static_cast<float*>(keep(upload(alphas)));
                float* dBeta  = static_cast<float*>(keep(upload(betas)));
                if(tc.scalars == Scalars::DeviceShared)
                {
                    alphaArg = tc.misaligned ? uploadMisaligned(alphas) : dAlpha;
                    betaArg  = tc.misaligned ? uploadMisaligned(betas) : dBeta;
                }
                else
                {
                    int64_t stride = 1;
                    ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                              HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE,
                                                              &stride,
                                                              sizeof(stride)),
                              HIPBLAS_STATUS_SUCCESS);
                    ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                              HIPBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE,
                                                              &stride,
                                                              sizeof(stride)),
                              HIPBLAS_STATUS_SUCCESS);
                    std::vector<const float*> ap(groups), bp(groups);
                    for(int g = 0; g < groups; g++)
                    {
                        ap[g] = dAlpha + g;
                        bp[g] = dBeta + g;
                    }
                    alphaArg = tc.misaligned ? uploadMisaligned(ap) : keep(upload(ap));
                    betaArg  = tc.misaligned ? uploadMisaligned(bp) : keep(upload(bp));
                }
            }

            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            uint64_t wsLimit = kWorkspace;
            ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                          pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                      HIPBLAS_STATUS_SUCCESS);
            auto setHint = [&](hipblasLtMatmulPreferenceAttributes_t attr, int64_t v) {
                ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref, attr, &v, sizeof(v)),
                          HIPBLAS_STATUS_SUCCESS);
            };
            int64_t maxM   = *std::max_element(m.begin(), m.end());
            int64_t maxN   = *std::max_element(n.begin(), n.end());
            int64_t totalN = std::accumulate(n.begin(), n.end(), int64_t(0));
            int64_t totalM = std::accumulate(m.begin(), m.end(), int64_t(0));
            if(tc.totalRowsHint)
                setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT, totalM);
            else if(!tc.fixedM)
                setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT, maxM);
            if(tc.totalColsHint)
                setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT, totalN);
            else
                setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT, maxN);
            setHint(HIPBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM, 32);
            if(tc.averageHints)
            {
                setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS, totalM / groups);
                setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS, totalN / groups);
            }

            const bool nativeCandidate
                = tc.nativeCandidate && (onArch("gfx942") || onArch("gfx950"));
            std::vector<hipblasLtMatmulHeuristicResult_t> results(nativeCandidate ? 64 : 1);
            int                                           count = 0;
            ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                      desc,
                                                      layA,
                                                      layB,
                                                      layC,
                                                      layD,
                                                      pref,
                                                      int(results.size()),
                                                      results.data(),
                                                      &count),
                      HIPBLAS_STATUS_SUCCESS);
            if(count == 0)
            {
                ASSERT_FALSE(nativeCandidate && kFullDeviceLibrary)
                    << "the device library has no grouped solution for this problem";
                GTEST_SKIP() << "No grouped solution in the loaded library";
            }
            hipblasLtMatmulHeuristicResult_t result = results[0];

            void* ws = allocWorkspace();

            ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
            auto ptrArray = [&](const GroupedMatrix& x) {
                return tc.misaligned ? uploadMisaligned(x.ptrs) : x.ptrArray;
            };
            void* const aPtrs  = ptrArray(A);
            void* const bPtrs  = ptrArray(B);
            void* const cPtrs  = ptrArray(C);
            void* const dPtrs  = ptrArray(D);
            auto        matmul = [&] {
                return hipblasLtMatmul(handle,
                                       desc,
                                       alphaArg,
                                       aPtrs,
                                       layA,
                                       bPtrs,
                                       layB,
                                       betaArg,
                                       cPtrs,
                                       layC,
                                       dPtrs,
                                       layD,
                                       &result.algo,
                                       ws,
                                       kWorkspace,
                                       stream);
            };
            if(nativeCandidate)
            {
                int pick = 0, gemmKernels = 0;
                for(; pick < count; pick++)
                {
                    result = results[pick];
                    ASSERT_EQ(matmul(), HIPBLAS_STATUS_SUCCESS);
                    if(gemmReadsNativeArgs(handle, desc, gemmKernels))
                        break;
                }
                ASSERT_LT(pick, count)
                    << "none of " << count << " candidates reads native arguments";
                if(onArch("gfx950"))
                    EXPECT_EQ(pick, 0) << "the first candidate does not read native arguments";
                ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            }
            ASSERT_LE(result.workspaceSize, kWorkspace);

            auto expectD = [&](const GroupedMatrix& x, const std::vector<float>& alpha) {
                std::vector<uint16_t> out(x.hostData.size());
                ASSERT_EQ(hipMemcpy(out.data(),
                                    x.deviceData,
                                    out.size() * sizeof(uint16_t),
                                    hipMemcpyDeviceToHost),
                          hipSuccess);

                for(int g = 0; g < groups; g++)
                {
                    SCOPED_TRACE(testing::Message() << "group " << g << " m=" << m[g]
                                                    << " n=" << n[g] << " k=" << k[g]);
                    int mismatches = 0;
                    for(int64_t j = 0; j < n[g]; j++)
                        for(int64_t i = 0; i < m[g]; i++)
                        {
                            float acc = 0.f;
                            for(int64_t p = 0; p < k[g]; p++)
                            {
                                float a = transA ? A.at(tc.type, g, p, i) : A.at(tc.type, g, i, p);
                                float b = transB ? B.at(tc.type, g, j, p) : B.at(tc.type, g, p, j);
                                acc += a * b;
                            }
                            float expect = alpha[g] * acc + betas[g] * C.at(tc.type, g, i, j);
                            float got
                                = toFloat(tc.type, out[x.offset[g] + size_t(j * x.ld[g] + i)]);
                            if(got != expect && mismatches++ < 5)
                                ADD_FAILURE() << "D(" << i << "," << j << ") = " << got
                                              << ", expected " << expect;
                        }
                    EXPECT_EQ(mismatches, 0);
                }
                x.expectWrittenOnlyInside(out, m, n);
            };
            auto matmulAndCheck = [&]() {
                D.resetToUnwritten();
                ASSERT_EQ(matmul(), HIPBLAS_STATUS_SUCCESS);
                ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
                expectD(D, alphas);
            };
            matmulAndCheck();
            const bool encodable
                = !tc.misaligned && tc.uniformLdD <= std::numeric_limits<int32_t>::max();
            expectLaunchPath(handle, desc, stream, encodable, matmul);

            if(tc.replayMixedPaths)
            {
                ASSERT_EQ(tc.scalars, Scalars::Host);
                GroupedMatrix D2, D3;
                for(GroupedMatrix* x : {&D2, &D3})
                {
                    x->init(capM, capN, tc.fixedM, tc.type, rng);
                    x->rows = m;
                    x->cols = n;
                }
                const std::vector<float> alphas2(groups, -1.f), alphas3(groups, 3.f);
                const auto               misLays = layouts(true);
                ScopeExit                destroyLays{[&] {
                    for(auto l : misLays)
                        hipblasLtMatrixLayoutDestroy(l);
                }};

                void* const misA = uploadMisaligned(A.ptrs);
                void* const misB = uploadMisaligned(B.ptrs);
                void* const misC = uploadMisaligned(C.ptrs);
                void* const misD = uploadMisaligned(D2.ptrs);

                auto call = [&](const std::array<hipblasLtMatrixLayout_t, 4>& l,
                                const void*                                   a,
                                const void*                                   b,
                                const void*                                   c,
                                void*                                         d,
                                const std::vector<float>&                     alpha) {
                    return hipblasLtMatmul(handle,
                                           desc,
                                           alpha.data(),
                                           a,
                                           l[0],
                                           b,
                                           l[1],
                                           betaArg,
                                           c,
                                           l[2],
                                           d,
                                           l[3],
                                           &result.algo,
                                           ws,
                                           kWorkspace,
                                           stream);
                };
                ASSERT_EQ(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), hipSuccess);
                const hipblasStatus_t statuses[]
                    = {call(lays, aPtrs, bPtrs, cPtrs, dPtrs, alphas),
                       call(misLays, misA, misB, misC, misD, alphas2),
                       call(lays, aPtrs, bPtrs, cPtrs, D3.ptrArray, alphas3)};
                hipGraph_t graph = nullptr;
                ASSERT_EQ(hipStreamEndCapture(stream, &graph), hipSuccess);
                ScopeExit destroyGraph{[&] { static_cast<void>(hipGraphDestroy(graph)); }};
                for(hipblasStatus_t status : statuses)
                    EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
                int        gemmKernels = 0;
                const bool native
                    = gemmReadsNativeArgs(handle, desc, gemmKernels) && encodable && nativeArgsOn();
                EXPECT_EQ(kernelNodes(graph), native ? gemmKernels + 3 : 3 * (gemmKernels + 1));

                hipGraphExec_t exec = nullptr;
                ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);
                ScopeExit destroyExec{[&] { static_cast<void>(hipGraphExecDestroy(exec)); }};
                for(GroupedMatrix* x : {&D, &D2, &D3})
                    x->resetToUnwritten();
                ASSERT_EQ(hipGraphLaunch(exec, stream), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
                expectD(D, alphas);
                expectD(D2, alphas2);
                expectD(D3, alphas3);
            }

            // New shapes go straight into the device arrays the layouts point to; the
            // heuristic is not run again.
            for(size_t rerun = 0; rerun < tc.reruns.size(); rerun++)
            {
                const auto& shapes = tc.reruns[rerun];
                if(!tc.rerunSettings.empty())
                {
                    const auto& [fastAccum, order] = tc.rerunSettings.at(rerun);
                    ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                              HIPBLASLT_MATMUL_DESC_FAST_ACCUM,
                                                              &fastAccum,
                                                              sizeof(fastAccum)),
                              HIPBLAS_STATUS_SUCCESS);
                    ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                                  desc,
                                  HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT,
                                  &order,
                                  sizeof(order)),
                              HIPBLAS_STATUS_SUCCESS);
                }
                for(int g = 0; g < groups; g++)
                {
                    m[g] = shapes[g].m;
                    n[g] = shapes[g].n;
                    k[g] = shapes[g].k;
                }
                auto rewrite = [&](hipblasLtMatrixLayout_t           layout,
                                   hipblasLtMatrixLayoutAttribute_t attr,
                                   const std::vector<int64_t>&      values) {
                    void*  array   = nullptr;
                    size_t written = 0;
                    ASSERT_EQ(hipblasLtMatrixLayoutGetAttribute(
                                  layout, attr, &array, sizeof(array), &written),
                              HIPBLAS_STATUS_SUCCESS);
                    ASSERT_NE(array, nullptr);
                    std::vector<int32_t> narrow(values.begin(), values.end());
                    bool                 wide  = tc.width == HIPBLASLT_INTEGER_WIDTH_64;
                    const void*          src   = wide ? static_cast<const void*>(values.data())
                                                      : static_cast<const void*>(narrow.data());
                    size_t               bytes = values.size() * (wide ? 8 : 4);
                    ASSERT_EQ(hipMemcpy(array, src, bytes, hipMemcpyHostToDevice), hipSuccess);
                };
                const auto rowsAttr = HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY;
                const auto colsAttr = HIPBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY;
                rewrite(layA, rowsAttr, transA ? k : m);
                rewrite(layA, colsAttr, transA ? m : k);
                rewrite(layB, rowsAttr, transB ? n : k);
                rewrite(layB, colsAttr, transB ? k : n);
                for(auto layout : {layC, layD})
                {
                    rewrite(layout, rowsAttr, m);
                    rewrite(layout, colsAttr, n);
                }
                if(tc.callerErrorPending)
                {
                    void* unused = nullptr;
                    ASSERT_EQ(hipMalloc(&unused, SIZE_MAX), hipErrorOutOfMemory);
                }
                matmulAndCheck();
                if(tc.callerErrorPending)
                    EXPECT_EQ(hipGetLastError(), hipErrorOutOfMemory)
                        << "the call consumed the caller's error";
            }
        }

        // The scale mode applies to both A and B.
        hipblasLtMatmulDesc_t makeTNDesc(hipblasLtMatmulMatrixScale_t mode)
        {
            hipblasLtMatmulDesc_t desc = nullptr;
            EXPECT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                          desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)),
                      HIPBLAS_STATUS_SUCCESS);
            for(auto attr : {HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE})
                EXPECT_EQ(hipblasLtMatmulDescSetAttribute(desc, attr, &mode, sizeof(mode)),
                          HIPBLAS_STATUS_SUCCESS);
            return desc;
        }

        // MX grouped GEMM, D = alpha * (sA . A)^T (sB . B) + beta * C, with A K x M and B K x N
        // per group, against a host reference. The values make every product and sum exact
        // in FP32, so D must equal the reference rounded to outType. With launchAs set, the
        // algo found for mode is launched with the descriptor switched to launchAs, and
        // hipblasLtMatmul must refuse it.
        void runMX(hipDataType                                 elemType,
                   hipDataType                                 outType,
                   hipblasLtMatmulMatrixScale_t                mode,
                   const std::vector<GroupShape>&              shapes,
                   std::optional<hipblasLtMatmulMatrixScale_t> launchAs = std::nullopt)
        {
            runMX(elemType, elemType, outType, mode, shapes, launchAs);
        }

        // totalColsHint bounds N by the max-total-cols hint instead of the max-cols hint.
        void runMX(hipDataType                                 typeA,
                   hipDataType                                 typeB,
                   hipDataType                                 outType,
                   hipblasLtMatmulMatrixScale_t                mode,
                   const std::vector<GroupShape>&              shapes,
                   std::optional<hipblasLtMatmulMatrixScale_t> launchAs      = std::nullopt,
                   bool                                        totalColsHint = false)
        {
            const bool preSwizzled  = mode == HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
            const MXScaleMode scale = mxScaleMode(mode);
            const MXPadding   pad   = mxPadding(scale.block);
            if(preSwizzled && pad.freeMultiple != 32)
                GTEST_SKIP() << "Pre-swizzled MX scales are defined for gfx950 only";
            const int    groups = int(shapes.size());
            std::mt19937 rng(4321 + groups);
            std::vector<int64_t> m, n, k;
            for(auto& s : shapes)
            {
                m.push_back(s.m);
                n.push_back(s.n);
                k.push_back(s.k);
            }

            MXOperand A, B;
            A.init(k, m, typeA, scale, pad, preSwizzled, rng);
            B.init(k, n, typeB, scale, pad, preSwizzled, rng);
            GroupedMatrix C, D;
            C.init(m, n, false, outType, rng);
            D.init(m, n, false, outType, rng);

            auto layA = makeLayout(typeA, groups, &k, &m, &k, HIPBLASLT_INTEGER_WIDTH_32);
            auto layB = makeLayout(typeB, groups, &k, &n, &k, HIPBLASLT_INTEGER_WIDTH_32);
            auto layC = makeLayout(outType, groups, &m, &n, &C.ld, HIPBLASLT_INTEGER_WIDTH_32);
            auto layD = makeLayout(outType, groups, &m, &n, &D.ld, HIPBLASLT_INTEGER_WIDTH_32);

            hipblasLtMatmulDesc_t       desc   = makeTNDesc(mode);
            hipblasLtMatmulPreference_t pref   = nullptr;
            hipStream_t                 stream = nullptr;
            ScopeExit                   cleanup{[&] {
                if(stream)
                    static_cast<void>(hipStreamDestroy(stream));
                if(pref)
                    hipblasLtMatmulPreferenceDestroy(pref);
                hipblasLtMatmulDescDestroy(desc);
                for(auto l : {layA, layB, layC, layD})
                    hipblasLtMatrixLayoutDestroy(l);
            }};
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                      HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                      &A.scalePtrArray,
                                                      sizeof(A.scalePtrArray)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                      HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                      &B.scalePtrArray,
                                                      sizeof(B.scalePtrArray)),
                      HIPBLAS_STATUS_SUCCESS);

            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            uint64_t wsLimit = kWorkspace;
            ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                          pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                      HIPBLAS_STATUS_SUCCESS);
            auto setHint = [&](hipblasLtMatmulPreferenceAttributes_t attr, int64_t v) {
                ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref, attr, &v, sizeof(v)),
                          HIPBLAS_STATUS_SUCCESS);
            };
            setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT,
                    *std::max_element(m.begin(), m.end()));
            if(totalColsHint)
                setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT,
                        std::accumulate(n.begin(), n.end(), int64_t(0)));
            else
                setHint(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT,
                        *std::max_element(n.begin(), n.end()));
            setHint(HIPBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM,
                    std::accumulate(k.begin(), k.end(), int64_t(0)) / groups);

            hipblasLtMatmulHeuristicResult_t result{};
            int                              count = 0;
            ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                          handle, desc, layA, layB, layC, layD, pref, 1, &result, &count),
                      HIPBLAS_STATUS_SUCCESS);
            if(count == 0)
                GTEST_SKIP() << "No grouped MX solution in the loaded library";
            EXPECT_TRUE(isMXKernel(hipblaslt_ext::getKernelNameFromAlgo(handle, result.algo)));

            void* ws = allocWorkspace();
            ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
            const float alpha = 2.f, beta = 1.f;
            auto        launch = [&] {
                return hipblasLtMatmul(handle,
                                       desc,
                                       &alpha,
                                       A.ptrArray,
                                       layA,
                                       B.ptrArray,
                                       layB,
                                       &beta,
                                       C.ptrArray,
                                       layC,
                                       D.ptrArray,
                                       layD,
                                       &result.algo,
                                       ws,
                                       kWorkspace,
                                       stream);
            };
            if(launchAs)
            {
                for(auto attr :
                    {HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE})
                    ASSERT_EQ(
                        hipblasLtMatmulDescSetAttribute(desc, attr, &*launchAs, sizeof(*launchAs)),
                        HIPBLAS_STATUS_SUCCESS);
                EXPECT_EQ(launch(), HIPBLAS_STATUS_INVALID_VALUE);
                return;
            }
            D.resetToUnwritten();
            ASSERT_EQ(launch(), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            expectLaunchPath(handle, desc, stream, true, launch);

            std::vector<uint16_t> out(D.hostData.size());
            ASSERT_EQ(hipMemcpy(out.data(),
                                D.deviceData,
                                out.size() * sizeof(uint16_t),
                                hipMemcpyDeviceToHost),
                      hipSuccess);
            for(int g = 0; g < groups; g++)
            {
                SCOPED_TRACE(testing::Message()
                             << "group " << g << " m=" << m[g] << " n=" << n[g] << " k=" << k[g]);
                int mismatches = 0;
                for(int64_t j = 0; j < n[g]; j++)
                    for(int64_t i = 0; i < m[g]; i++)
                    {
                        float acc = 0.f;
                        for(int64_t p = 0; p < k[g]; p++)
                            acc += A.at(g, p, i) * B.at(g, p, j);
                        float expect = toFloat(
                            outType, fromFloat(outType, alpha * acc + beta * C.at(outType, g, i, j)));
                        float got = toFloat(outType, out[D.offset[g] + size_t(j * D.ld[g] + i)]);
                        if(got != expect && mismatches++ < 5)
                            ADD_FAILURE() << "D(" << i << "," << j << ") = " << got
                                          << ", expected " << expect;
                    }
                EXPECT_EQ(mismatches, 0);
            }
            D.expectWrittenOnlyInside(out, m, n);
        }

        void checkSkipsOutOfRangeSizes(int32_t width);
    };

    // The 1 x 1 x 1 group comes first, so a kernel that needs a minimum M would read before
    // the start of A. Skips where every NN kernel needs one (gfx950 FP16 needs M >= 8).
    TEST_F(GroupedMatmul, smoke_Fp16NN)
    {
        Case tc;
        tc.groups = {{1, 1, 1}, {64, 48, 32}, {17, 5, 64}, {128, 96, 16}, {33, 70, 40}};
        run(tc);
    }

    TEST_F(GroupedMatmul, smoke_EmptyGroupsAndZeroK)
    {
        Case tc;
        tc.opA    = HIPBLAS_OP_T;
        tc.groups = {{0, 16, 16}, {32, 32, 0}, {24, 0, 8}, {40, 20, 24}, {16, 16, 0}, {8, 0, 8}};
        run(tc);
    }

    TEST_F(GroupedMatmul, smoke_Fp16TN64BitDims)
    {
        Case tc;
        tc.opA    = HIPBLAS_OP_T;
        tc.width  = HIPBLASLT_INTEGER_WIDTH_64;
        tc.groups = {{48, 40, 32}, {16, 72, 8}, {96, 8, 64}};
        run(tc);
    }

    // Skips where every TT kernel needs a minimum N (gfx950 FP16 does).
    TEST_F(GroupedMatmul, smoke_Fp16TT)
    {
        Case tc;
        tc.opA    = HIPBLAS_OP_T;
        tc.opB    = HIPBLAS_OP_T;
        tc.groups = {{40, 24, 16}, {8, 64, 48}, {72, 72, 8}};
        run(tc);
    }

    // Skips where the library has no grouped BF16 kernels (gfx950 ships FP16 only).
    TEST_F(GroupedMatmul, smoke_Bf16NN)
    {
        Case tc;
        tc.type   = HIP_R_16BF;
        tc.groups = {{48, 40, 32}, {16, 72, 8}, {96, 8, 64}};
        run(tc);
    }

    // Shapes change on the device between calls; the launch setup from the first call is
    // reused because the hints and the algo are unchanged.
    TEST_F(GroupedMatmul, smoke_ShapesChangeBetweenCalls)
    {
        Case tc;
        tc.opA    = HIPBLAS_OP_T;
        tc.groups = {{64, 64, 32}, {48, 32, 64}, {96, 80, 16}, {32, 16, 32}};
        tc.reruns = {{{16, 64, 8}, {48, 0, 64}, {5, 3, 0}, {32, 16, 31}}};
        run(tc);
    }

    // FAST_ACCUM and the uniform summation order change between calls, so each call builds its
    // launch setup again. FP16 has one kernel for every setting, so none is refused.
    TEST_F(GroupedMatmul, smoke_AccumulationSettingsChangeBetweenCalls)
    {
        Case tc;
        tc.opA           = HIPBLAS_OP_T;
        tc.groups        = {{64, 64, 32}, {48, 32, 64}, {96, 80, 16}};
        tc.reruns        = {tc.groups, tc.groups, tc.groups, tc.groups};
        tc.rerunSettings = {{1, 0}, {0, 0}, {0, 0}, {1, 1}};
        run(tc);
    }

    // The launch setup holds the kernel arguments of one accumulation variant, so a call may reuse
    // it only under the settings it was built with. The API log says which calls reused it. The
    // logger reads its environment once per process, hence the new process.
    TEST_F(GroupedMatmul, smoke_LaunchSetupFollowsTheAccumulationSettings)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        const auto log = std::filesystem::path(::testing::TempDir()) / "grouped_launch_reuse.log";
        {
            test_env::ScopedEnv level("HIPBLASLT_LOG_LEVEL", nullptr);
            test_env::ScopedEnv mask("HIPBLASLT_LOG_MASK", "16");
            test_env::ScopedEnv file("HIPBLASLT_LOG_FILE", log.string().c_str());
            const auto launchWithEverySetting = [&] {
                Case tc;
                tc.opA    = HIPBLAS_OP_T;
                tc.groups = {{64, 64, 32}, {48, 32, 64}};
                tc.reruns.assign(5, tc.groups);
                tc.rerunSettings = {{0, 0}, {0, 0}, {1, 0}, {0, 0}, {0, 1}};
                run(tc);
                TearDown(); // std::exit skips it
                std::exit(HasFailure() ? 1 : 0);
            };
            EXPECT_EXIT(launchWithEverySetting(), ::testing::ExitedWithCode(0), "");
        }
        std::ifstream in(log);
        std::string   reused;
        bool          logged = false;
        for(std::string line; std::getline(in, line); logged = true)
            if(const auto at = line.find("reuse"); at != std::string::npos)
                if(const auto digit = line.find_first_of("01", at); digit != std::string::npos)
                    reused += line[digit];
        in.close(); // Windows does not remove an open file
        std::filesystem::remove(log);
        ASSERT_TRUE(logged) << "the new process wrote no API log";
        if(reused.empty())
            GTEST_SKIP() << "No grouped solution in the loaded library";
        // run() calls once, captures the same call again, and then makes the five reruns.
        EXPECT_EQ(reused, "0101000") << "one digit per call, 1 if it reused the launch setup";
    }

    // An error the caller left unread is not the record pack's launch failure: each call
    // with the launch setup reused succeeds, and leaves the error for the caller to read.
    TEST_F(GroupedMatmul, smoke_CallerErrorPendingIsNotALaunchFailure)
    {
        Case tc;
        // T/N has grouped solutions on gfx942 and gfx950; N/N has none on gfx950.
        tc.opA                = HIPBLAS_OP_T;
        tc.groups             = {{64, 48, 32}, {17, 5, 64}, {33, 70, 40}};
        tc.reruns             = {tc.groups, tc.groups};
        tc.callerErrorPending = true;
        run(tc);
    }

    // All groups share M: the rows arrays of A, C and D are null so the scalar ROWS applies,
    // and every ld array is null with LD = 0 (packed).
    TEST_F(GroupedMatmul, smoke_Fp16NNFixedMPacked)
    {
        Case tc;
        tc.fixedM = true;
        tc.groups = {{64, 10, 32}, {64, 0, 32}, {64, 77, 16}, {64, 3, 64}};
        run(tc);
    }

    // All groups share N: the cols arrays of B, C and D are null so the scalar COLS applies.
    TEST_F(GroupedMatmul, smoke_Fp16TNFixedN)
    {
        Case tc;
        tc.opA    = HIPBLAS_OP_T;
        tc.fixedN = true;
        tc.groups = {{64, 40, 32}, {0, 40, 16}, {17, 40, 64}, {96, 40, 0}, {33, 40, 8}};
        run(tc);
    }

    // HIPBLASLT_GROUPED_NATIVE_ARGS=0 packs records for every kernel, including those the
    // other tests run from native arguments.
    TEST_F(GroupedMatmul, smoke_PackedRecordsWithNativeArgsOff)
    {
        test_env::ScopedEnv off("HIPBLASLT_GROUPED_NATIVE_ARGS", "0");
        {
            Case tc;
            tc.opA    = HIPBLAS_OP_T;
            tc.width  = HIPBLASLT_INTEGER_WIDTH_64;
            tc.groups = {{48, 40, 32}, {16, 72, 8}, {96, 8, 64}, {8, 8, 0}};
            run(tc);
        }
        {
            Case tc;
            tc.opA     = HIPBLAS_OP_T;
            tc.scalars = Scalars::DevicePerGroup;
            tc.groups  = {{32, 32, 32}, {16, 48, 8}, {40, 8, 24}};
            run(tc);
        }
        {
            Case tc;
            tc.opA    = HIPBLAS_OP_T;
            tc.fixedM = true;
            tc.groups = {{64, 10, 32}, {64, 0, 32}, {64, 77, 16}};
            run(tc);
        }
    }

    // Native arguments cannot encode an array that is not 4-byte aligned, so these calls pack
    // records.
    TEST_F(GroupedMatmul, smoke_MisalignedArraysPackRecords)
    {
        const std::pair<int32_t, Scalars> setups[]
            = {{HIPBLASLT_INTEGER_WIDTH_32, Scalars::Host},
               {HIPBLASLT_INTEGER_WIDTH_64, Scalars::DevicePerGroup},
               {HIPBLASLT_INTEGER_WIDTH_32, Scalars::DeviceShared}};
        for(auto [width, scalars] : setups)
        {
            SCOPED_TRACE(testing::Message() << (width == HIPBLASLT_INTEGER_WIDTH_64 ? 64 : 32)
                                            << "-bit sizes, scalars " << int(scalars));
            Case tc;
            tc.opA        = HIPBLAS_OP_T;
            tc.width      = width;
            tc.scalars    = scalars;
            tc.misaligned = true;
            tc.groups     = {{48, 40, 32}, {16, 72, 8}, {96, 8, 64}};
            run(tc);
        }
    }

    // Without groupedNativeArgs in the library, every call would pack records, which the
    // launch path checks of the other tests accept.
    TEST_F(GroupedMatmul, smoke_NativeArgsTargetsRunACandidateFromThem)
    {
        if(!onArch("gfx942") && !onArch("gfx950"))
            GTEST_SKIP() << "native grouped arguments are for gfx942 and gfx950";
        Case tc;
        tc.opA             = HIPBLAS_OP_T;
        tc.nativeCandidate = true;
        tc.groups          = {{48, 40, 32}, {16, 72, 8}, {96, 8, 64}};
        run(tc);
    }

    // Each launch of a graph keeps the arguments it was captured with, though the calls
    // share a launch, stream and workspace and alternate between native arguments and records.
    TEST_F(GroupedMatmul, smoke_GraphReplaysNativeAndPackedCalls)
    {
        Case tc;
        tc.opA              = HIPBLAS_OP_T;
        tc.nativeCandidate  = true;
        tc.replayMixedPaths = true;
        tc.groups           = {{48, 40, 32}, {16, 72, 8}, {96, 8, 64}};
        run(tc);
    }

    // Nor a uniform size or leading dimension above INT32_MAX, here D's.
    TEST_F(GroupedMatmul, smoke_UniformLdAboveInt32MaxPacksRecords)
    {
        Case tc;
        tc.opA        = HIPBLAS_OP_T;
        tc.fixedN     = true;
        tc.uniformLdD = int64_t{std::numeric_limits<int32_t>::max()} + 1;
        tc.groups     = {{48, 1, 32}, {16, 1, 8}, {96, 1, 64}};
        run(tc);
    }

    // Very uneven N bounded only by the max-total-cols hint, with no per-group max.
    TEST_F(GroupedMatmul, smoke_TotalColsHint)
    {
        Case tc;
        tc.fixedM        = true;
        tc.totalColsHint = true;
        tc.groups        = {{96, 1, 32}, {96, 40, 32}, {96, 0, 32}, {96, 130, 32}, {96, 9, 32},
                            {96, 64, 32}, {96, 2, 32}, {96, 31, 32}};
        run(tc);
    }

    // Columns are redistributed across groups with the same total, as in an MoE layer.
    TEST_F(GroupedMatmul, smoke_TotalColsHintRedistributed)
    {
        Case tc;
        tc.opA           = HIPBLAS_OP_T;
        tc.totalColsHint = true;
        tc.groups        = {{80, 70, 32}, {80, 70, 32}, {80, 70, 32}, {80, 70, 32}};
        tc.reruns        = {{{80, 0, 32}, {80, 270, 32}, {80, 3, 32}, {80, 7, 32}}};
        run(tc);
    }

    // Device pointer mode: one alpha/beta shared by all groups, then per-group alpha/beta
    // through pointer arrays (ALPHA/BETA_BATCH_STRIDE = 1).
    TEST_F(GroupedMatmul, smoke_DeviceScalars)
    {
        for(Scalars s : {Scalars::DeviceShared, Scalars::DevicePerGroup})
        {
            SCOPED_TRACE(int(s));
            Case tc;
            tc.opA     = HIPBLAS_OP_T;
            tc.scalars = s;
            tc.groups  = {{32, 32, 32}, {16, 48, 8}, {40, 8, 24}, {8, 8, 0}};
            run(tc);
        }
    }

    // Very uneven M bounded only by the max-total-rows hint, with the average hints set.
    TEST_F(GroupedMatmul, smoke_TotalRowsAndAverageHints)
    {
        Case tc;
        tc.opA           = HIPBLAS_OP_T;
        tc.totalRowsHint = true;
        tc.averageHints  = true;
        tc.groups        = {{1, 48, 32}, {90, 48, 32}, {0, 48, 32}, {33, 48, 32}, {130, 48, 32}};
        run(tc);
    }

    // Far more groups than columns, as in an MoE layer at decode sizes, so most of the
    // grid has no tile: the groups with columns sit on both sides of 64- and 384-group
    // boundaries, and the second call moves every column into the last group.
    TEST_F(GroupedMatmul, smoke_ManyGroupsFewColumns)
    {
        Case tc;
        tc.opA           = HIPBLAS_OP_T;
        tc.totalColsHint = true;
        tc.groups.assign(500, {96, 0, 32});
        std::vector<GroupShape> lastGroupOnly = tc.groups;
        const std::pair<int, int64_t> columns[]
            = {{0, 1}, {63, 7}, {64, 40}, {383, 3}, {384, 70}, {499, 2}};
        int64_t total = 0;
        for(auto [g, n] : columns)
        {
            tc.groups[g].n = n;
            total += n;
        }
        lastGroupOnly.back().n = total;
        tc.reruns              = {lastGroupOnly};
        run(tc);
    }

    // Every column in a group of its own, each a partial tile: the grid from the
    // max-total-cols hint has exactly the real tiles when MacroTile1 >= 16, so a smaller
    // grid would leave groups unwritten.
    TEST_F(GroupedMatmul, smoke_EveryColumnInItsOwnGroup)
    {
        Case tc;
        tc.opA           = HIPBLAS_OP_T;
        tc.totalColsHint = true;
        tc.groups.assign(200, {150, 0, 24});
        for(int g = 7; g < 200; g += 13)
            tc.groups[g].n = 1;
        run(tc);
    }

    // The same along M, bounded by the max-total-rows hint.
    TEST_F(GroupedMatmul, smoke_ManyGroupsFewRows)
    {
        Case tc;
        tc.opA           = HIPBLAS_OP_T;
        tc.totalRowsHint = true;
        tc.groups.assign(300, {0, 48, 32});
        for(int g = 2; g < 300; g += 15)
            tc.groups[g].m = 1 + g % 5;
        tc.groups.back().m = 3;
        run(tc);
    }

    // All groups share K: the K side of A and B uses the scalar ROWS/COLS attribute.
    TEST_F(GroupedMatmul, smoke_Fp16TNFixedK)
    {
        Case tc;
        tc.opA    = HIPBLAS_OP_T;
        tc.fixedK = true;
        tc.groups = {{64, 48, 40}, {17, 5, 40}, {128, 96, 40}, {0, 8, 40}};
        run(tc);
    }

    // count groups of uneven shapes; one in five is empty (M = 0 or N = 0) and some have
    // K = 0. Grouped kernels on 64-lane waves search the groups 64 at a time, loading up to
    // 384 per round trip, so 65 groups cross the first boundary and 385 or more both. Group 0
    // is not empty: lanes past the last group read group 0's sizes, so a workgroup wrongly
    // resolved past the last group writes something only if group 0 has tiles.
    std::vector<GroupShape> unevenGroups(int count)
    {
        std::vector<GroupShape> groups;
        for(int g = 0; g < count; g++)
            groups.push_back({g % 10 == 1 ? 0 : 8 * (1 + g % 7),
                              g % 10 == 5 ? 0 : 8 * (1 + g / 7 % 5),
                              g % 13 == 7 ? 0 : 16 * (1 + g % 3)});
        return groups;
    }

    // count groups, all through one heuristic call: its host time grows with the group count.
    // The first call has equal groups, so the grid sized from the max-rows and max-cols hints
    // has exactly one workgroup per tile and no surplus workgroup can cover a tile that
    // another missed. The same launch then runs unevenGroups(count), which fits within the
    // hints, then only the first and only the last group non-empty, so most workgroups have
    // no tile and must write nothing. Alpha and beta are per group, so a tile computed with
    // another group's arguments also gets that group's scalars.
    Case manyGroups(int count)
    {
        Case tc;
        tc.opA     = HIPBLAS_OP_T;
        tc.scalars = Scalars::DevicePerGroup;
        tc.groups.assign(count, {56, 40, 48});
        tc.reruns.push_back(unevenGroups(count));
        for(int nonEmpty : {0, count - 1})
        {
            std::vector<GroupShape> shapes(count, {0, 40, 48});
            shapes[nonEmpty] = {56, 40, 48};
            tc.reruns.push_back(shapes);
        }
        return tc;
    }

    TEST_F(GroupedMatmul, smoke_Fp16TN65Groups)
    {
        Case tc;
        tc.opA    = HIPBLAS_OP_T;
        tc.groups = unevenGroups(65);
        run(tc);
    }

    TEST_F(GroupedMatmul, smoke_Fp16TN400Groups)
    {
        run(manyGroups(400));
    }

    // 400 groups already cross both boundaries; 1000 add more round trips per search at
    // several times the host-reference cost, so they run outside the smoke tier.
    TEST_F(GroupedMatmul, pre_checkin_Fp16TN1000Groups)
    {
        run(manyGroups(1000));
    }

    // MXFP8 and MXFP4 with per-group scale tensors; K below and between multiples of the
    // kernels' 256 unroll, an empty group, and K = 0.
    const std::vector<GroupShape> kMXShapes = {
        {64, 48, 256}, {17, 5, 64}, {128, 96, 288}, {0, 16, 64}, {33, 70, 512}, {40, 24, 32}, {16, 16, 0}};

    TEST_F(GroupedMatmul, smoke_MXFP8TN)
    {
        runMX(HIP_R_8F_E4M3, HIP_R_16BF, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, kMXShapes);
    }

    TEST_F(GroupedMatmul, smoke_MXFP4TN)
    {
        runMX(HIP_R_4F_E2M1, HIP_R_16F, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, kMXShapes);
    }

    // The same with scales in the gfx950 pre-swizzled layout.
    TEST_F(GroupedMatmul, smoke_MXFP8TNPreSwizzled)
    {
        runMX(HIP_R_8F_E4M3,
              HIP_R_16BF,
              HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT,
              kMXShapes);
    }

    TEST_F(GroupedMatmul, smoke_MXFP4TNPreSwizzled)
    {
        runMX(HIP_R_4F_E2M1,
              HIP_R_16F,
              HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT,
              kMXShapes);
    }

    // An MoE layer's layout: 385 groups (experts) of the same M, few tokens (N) each, and
    // many groups without tokens. Group 0 has tokens, as in unevenGroups.
    TEST_F(GroupedMatmul, smoke_MXFP8TNPreSwizzled385Groups)
    {
        std::vector<GroupShape> shapes;
        for(int g = 0; g < 385; g++)
            shapes.push_back({64, g % 3 == 1 ? 0 : 1 + g % 17, 128});
        runMX(
            HIP_R_8F_E4M3, HIP_R_16BF, HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT, shapes);
    }

    // A pre-swizzled algo reads its scales in the 32x8 layout, so packed scales must
    // not launch it.
    TEST_F(GroupedMatmul, smoke_MXPackedScalesRefuseAPreSwizzledAlgo)
    {
        runMX(HIP_R_8F_E4M3,
              HIP_R_16BF,
              HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT,
              kMXShapes,
              HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    }

    // MXFP4 with a UE4M3 or UE5M3 scale for every 16 values; skips where the library has no
    // grouped kernels for these modes (gfx950 has none).
    TEST_F(GroupedMatmul, smoke_MXFP4TNVec16UE4M3)
    {
        runMX(HIP_R_4F_E2M1, HIP_R_16BF, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, kMXShapes);
    }

    TEST_F(GroupedMatmul, smoke_MXFP4TNVec16UE5M3)
    {
        runMX(HIP_R_4F_E2M1, HIP_R_16BF, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT, kMXShapes);
    }

    // Mixed MXFP4 A x MXFP8 B (MoE: MXFP4 expert weights, MXFP8 tokens), and the reverse.
    TEST_F(GroupedMatmul, smoke_MXFP4xMXFP8TNPreSwizzled)
    {
        runMX(HIP_R_4F_E2M1,
              HIP_R_8F_E4M3,
              HIP_R_16BF,
              HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT,
              kMXShapes);
    }

    TEST_F(GroupedMatmul, smoke_MXFP8xMXFP4TNPreSwizzled)
    {
        runMX(HIP_R_8F_E4M3,
              HIP_R_4F_E2M1,
              HIP_R_16BF,
              HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT,
              kMXShapes);
    }

    // An MoE decode step: 384 experts and 6 tokens, one in the last expert, with N bounded
    // by the max-total-cols hint; almost none of the grid has a tile.
    TEST_F(GroupedMatmul, smoke_MXFP4xMXFP8ManyGroupsFewColumns)
    {
        std::vector<GroupShape> shapes(384, {128, 0, 256});
        for(int g : {5, 63, 64, 200, 300, 383})
            shapes[g].n = 1;
        runMX(HIP_R_4F_E2M1,
              HIP_R_8F_E4M3,
              HIP_R_16BF,
              HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT,
              shapes,
              std::nullopt,
              true);
    }

    // With the same FP8 layouts, the MX scale modes select only MX kernels and the scalar
    // scale mode selects only non-MX kernels.
    TEST_F(GroupedMatmul, smoke_MXAndFP8SelectDifferentKernels)
    {
        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        uint64_t wsLimit = kWorkspace;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                  HIPBLAS_STATUS_SUCCESS);
        int mxFound = 0, fp8Found = 0;
        for(hipDataType outType : {HIP_R_16BF, HIP_R_8F_E4M3})
        {
            auto layA = makeLayout(
                HIP_R_8F_E4M3, 4, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 256, 128);
            auto layB = makeLayout(
                HIP_R_8F_E4M3, 4, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 256, 128);
            auto layD
                = makeLayout(outType, 4, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 128, 128);
            for(auto mode : {HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
                             HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT,
                             HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F})
            {
                SCOPED_TRACE(testing::Message() << "outType " << outType << " mode " << mode);
                const bool mx = mode != HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                hipblasLtMatmulDesc_t            desc = makeTNDesc(mode);
                hipblasLtMatmulHeuristicResult_t results[8]{};
                int                              count = 0;
                ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                              handle, desc, layA, layB, layD, layD, pref, 8, results, &count),
                          HIPBLAS_STATUS_SUCCESS);
                for(int i = 0; i < count; i++)
                {
                    std::string name = hipblaslt_ext::getKernelNameFromAlgo(handle, results[i].algo);
                    EXPECT_EQ(isMXKernel(name), mx) << name;
                }
                (mx ? mxFound : fp8Found) += count;
                hipblasLtMatmulDescDestroy(desc);
            }
            for(auto l : {layA, layB, layD})
                hipblasLtMatrixLayoutDestroy(l);
        }
        hipblasLtMatmulPreferenceDestroy(pref);
        if(mxFound == 0 || fp8Found == 0)
            GTEST_SKIP() << "Needs grouped MX and FP8 solutions in the loaded library";
    }

    TEST_F(GroupedMatmul, smoke_AttributeValidation)
    {
        // A negative group count is rejected.
        hipblasLtMatrixLayout_t layout = nullptr;
        ASSERT_EQ(hipblasLtGroupedMatrixLayoutCreate(&layout, HIP_R_16F, -1, nullptr, nullptr, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipblasLtGroupedMatrixLayoutCreate(&layout, HIP_R_16F, 4, nullptr, nullptr, nullptr),
                  HIPBLAS_STATUS_SUCCESS);

        // A grouped layout reports the grouped batch mode and cannot be switched out of it.
        int32_t mode = 0;
        size_t  written = 0;
        ASSERT_EQ(hipblasLtMatrixLayoutGetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &mode, sizeof(mode), &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(mode, HIPBLASLT_BATCH_MODE_GROUPED);
        int32_t grouped = HIPBLASLT_BATCH_MODE_GROUPED;
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &grouped, sizeof(grouped)),
                  HIPBLAS_STATUS_SUCCESS);
        int32_t strided = HIPBLASLT_BATCH_MODE_STRIDED;
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &strided, sizeof(strided)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        // The integer width defaults to 32-bit.
        int32_t width = -1;
        ASSERT_EQ(hipblasLtMatrixLayoutGetAttribute(layout,
                                                    HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH,
                                                    &width,
                                                    sizeof(width),
                                                    &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(width, HIPBLASLT_INTEGER_WIDTH_32);
        // Widths are enum values, not bit counts.
        for(int32_t badWidth : {2, 32, 64})
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(layout,
                                                        HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH,
                                                        &badWidth,
                                                        sizeof(badWidth)),
                      HIPBLAS_STATUS_INVALID_VALUE);
        // A valid width reads back.
        int32_t wide = HIPBLASLT_INTEGER_WIDTH_64;
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(layout,
                                                    HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH,
                                                    &wide,
                                                    sizeof(wide)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutGetAttribute(layout,
                                                    HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH,
                                                    &width,
                                                    sizeof(width),
                                                    &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(width, HIPBLASLT_INTEGER_WIDTH_64);
        // A dimension array pointer reads back.
        const void* rowsArray = reinterpret_cast<const void*>(0x1234);
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY, &rowsArray, sizeof(rowsArray)),
                  HIPBLAS_STATUS_SUCCESS);
        const void* readBack = nullptr;
        EXPECT_EQ(hipblasLtMatrixLayoutGetAttribute(layout,
                                                    HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY,
                                                    &readBack,
                                                    sizeof(readBack),
                                                    &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(readBack, rowsArray);
        hipblasLtMatrixLayoutDestroy(layout);

        // A regular layout cannot be switched to grouped mode or given grouped arrays.
        hipblasLtMatrixLayout_t regular = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&regular, HIP_R_16F, 8, 8, 8), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      regular, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &grouped, sizeof(grouped)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      regular, HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY, &rowsArray, sizeof(rowsArray)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        // Out-of-range batch modes are rejected and leave the mode unchanged.
        for(int32_t badMode : {3, 7, -1})
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          regular, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &badMode, sizeof(badMode)),
                      HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtMatrixLayoutGetAttribute(
                      regular, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &mode, sizeof(mode), &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(mode, HIPBLASLT_BATCH_MODE_STRIDED);
        // Pointer-array and strided modes are still accepted on a regular layout.
        int32_t ptrArray = HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      regular, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &ptrArray, sizeof(ptrArray)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      regular, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &strided, sizeof(strided)),
                  HIPBLAS_STATUS_SUCCESS);
        hipblasLtMatrixLayoutDestroy(regular);

        // Alpha/beta batch strides accept only 0 or 1; a valid stride reads back.
        hipblasLtMatmulDesc_t desc = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        int64_t stride = 2;
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE, &stride, sizeof(stride)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        stride = 1;
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE, &stride, sizeof(stride)),
                  HIPBLAS_STATUS_SUCCESS);
        int64_t strideOut = 0;
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(desc,
                                                  HIPBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE,
                                                  &strideOut,
                                                  sizeof(strideOut),
                                                  &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(strideOut, 1);
        hipblasLtMatmulDescDestroy(desc);

        // Size hints reject negative values; a valid hint reads back.
        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        int64_t hint = -1;
        EXPECT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT, &hint, sizeof(hint)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        hint = 4096;
        EXPECT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM, &hint, sizeof(hint)),
                  HIPBLAS_STATUS_SUCCESS);
        int64_t hintOut = 0;
        EXPECT_EQ(hipblasLtMatmulPreferenceGetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM,
                                                        &hintOut,
                                                        sizeof(hintOut),
                                                        &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hintOut, 4096);
        hipblasLtMatmulPreferenceDestroy(pref);
    }

    // No GPU work: every case is rejected before a kernel is selected or launched.
    TEST_F(GroupedMatmul, smoke_RejectsInvalidCalls)
    {
        std::vector<int64_t> dims = {8, 16};
        auto layA = makeLayout(HIP_R_16F, 2, &dims, &dims, nullptr, HIPBLASLT_INTEGER_WIDTH_32);
        auto layB = makeLayout(HIP_R_16F, 2, &dims, &dims, nullptr, HIPBLASLT_INTEGER_WIDTH_32);
        auto layD = makeLayout(HIP_R_16F, 2, &dims, &dims, nullptr, HIPBLASLT_INTEGER_WIDTH_32);
        auto layD3
            = makeLayout(HIP_R_16F, 3, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 8, 8);
        hipblasLtMatrixLayout_t regular = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&regular, HIP_R_16F, 8, 8, 8), HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatmulDesc_t desc = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        uint64_t wsLimit = kWorkspace;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                  HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatmulHeuristicResult_t result{};
        int                              count = 0;
        // D rows and cols come from arrays but no maximum hint is set.
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layA, layB, layD, layD, pref, 1, &result, &count),
                  HIPBLAS_STATUS_INVALID_VALUE);
        // Grouped A and B with regular C and D.
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layA, layB, regular, regular, pref, 1, &result, &count),
                  HIPBLAS_STATUS_INVALID_VALUE);
        // Group counts differ between layouts (2 vs 3).
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layA, layB, layD3, layD3, pref, 1, &result, &count),
                  HIPBLAS_STATUS_INVALID_VALUE);

        float alpha = 1.f, beta = 0.f;
        void* fake  = reinterpret_cast<void*>(0x1000);
        // No heuristic has run with this descriptor, so it holds no size hints.
        hipblasLtMatmulAlgo_t algo{};
        EXPECT_EQ(hipblasLtMatmul(handle,
                                  desc,
                                  &alpha,
                                  fake,
                                  layA,
                                  fake,
                                  layB,
                                  &beta,
                                  fake,
                                  layD,
                                  fake,
                                  layD,
                                  &algo,
                                  fake,
                                  kWorkspace,
                                  nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);

        // MX with K = 48, not a multiple of 32, MX on A only, and different MX modes on A and B.
        auto layK48 = makeLayout(
            HIP_R_8F_E4M3, 3, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 48, 8);
        auto layOut = makeLayout(
            HIP_R_16BF, 3, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 8, 8);
        hipblasLtMatmulDesc_t mxDesc = makeTNDesc(HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, mxDesc, layK48, layK48, layOut, layOut, pref, 1, &result, &count),
                  HIPBLAS_STATUS_INVALID_VALUE);
        // A 16-element scale block accepts K = 48 but not K = 40.
        hipblasLtMatmulDesc_t vec16Desc = makeTNDesc(HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT);
        EXPECT_NE(hipblasLtMatmulAlgoGetHeuristic(
                      handle, vec16Desc, layK48, layK48, layOut, layOut, pref, 1, &result, &count),
                  HIPBLAS_STATUS_INVALID_VALUE);
        auto layK40 = makeLayout(
            HIP_R_8F_E4M3, 3, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 40, 8);
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, vec16Desc, layK40, layK40, layOut, layOut, pref, 1, &result, &count),
                  HIPBLAS_STATUS_INVALID_VALUE);
        hipblasLtMatmulDescDestroy(vec16Desc);
        auto setScaleMode = [&](hipblasLtMatmulDescAttributes_t attr, hipblasLtMatmulMatrixScale_t mode) {
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(mxDesc, attr, &mode, sizeof(mode)),
                      HIPBLAS_STATUS_SUCCESS);
        };
        auto layK64 = makeLayout(
            HIP_R_8F_E4M3, 3, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 64, 8);
        setScaleMode(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, mxDesc, layK64, layK64, layOut, layOut, pref, 1, &result, &count),
                  HIPBLAS_STATUS_INVALID_VALUE);
        setScaleMode(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,
                     HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT);
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, mxDesc, layK64, layK64, layOut, layOut, pref, 1, &result, &count),
                  HIPBLAS_STATUS_INVALID_VALUE);
        hipblasLtMatmulDescDestroy(mxDesc);

        hipblasLtMatmulPreferenceDestroy(pref);
        hipblasLtMatmulDescDestroy(desc);
        for(auto l : {layA, layB, layD, layD3, regular, layK48, layK40, layK64, layOut})
            hipblasLtMatrixLayoutDestroy(l);
    }

    // The kernel records take a grouped layout's uniform leading dimension as a 32-bit
    // unsigned value, so a negative one is refused (ROCM-34592). A per-group ld array is in
    // device memory and is not checked.
    TEST_F(GroupedMatmul, smoke_RejectsNegativeUniformLeadingDimension)
    {
        constexpr int64_t m     = 128;
        auto              fixed = [&](int groups, uint64_t rows, uint64_t cols, int64_t ld) {
            auto l = makeLayout(HIP_R_16F,
                                groups,
                                nullptr,
                                nullptr,
                                nullptr,
                                HIPBLASLT_INTEGER_WIDTH_32,
                                rows,
                                cols);
            EXPECT_EQ(
                hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld)),
                HIPBLAS_STATUS_SUCCESS);
            return l;
        };
        // One group, M = 128 and N = K = 1, so a kernel launched with D's leading dimension
        // of -1 never uses it.
        auto layA = fixed(1, m, 1, m), layB = fixed(1, 1, 1, 1), layCD = fixed(1, m, 1, m);
        auto negA = fixed(1, m, 1, -1), negB = fixed(1, 1, 1, -1), negCD = fixed(1, m, 1, -1);
        // No groups: the matmul returns right after its checks, without an algo, pointers or
        // a launch, so it needs no grouped solution.
        auto emptyA = fixed(0, m, 1, m), emptyB = fixed(0, 1, 1, 1), emptyCD = fixed(0, m, 1, m);
        auto emptyNegA = fixed(0, m, 1, -1), emptyNegB = fixed(0, 1, 1, -1);
        auto emptyNegCD = fixed(0, m, 1, -1);

        hipblasLtMatmulDesc_t       desc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        ScopeExit                   cleanup{[&] {
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            for(auto l : {layA,
                          layB,
                          layCD,
                          negA,
                          negB,
                          negCD,
                          emptyA,
                          emptyB,
                          emptyCD,
                          emptyNegA,
                          emptyNegB,
                          emptyNegCD})
                hipblasLtMatrixLayoutDestroy(l);
        }};
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        uint64_t wsLimit = kWorkspace;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                  HIPBLAS_STATUS_SUCCESS);

        struct Case
        {
            const char*             name;
            hipblasStatus_t         expected;
            hipblasLtMatrixLayout_t a, b, c, d;
        };
        constexpr auto refused = HIPBLAS_STATUS_INVALID_VALUE;

        hipblasLtMatmulHeuristicResult_t result{};
        int                              count = 0;
        const Case heuristicCases[]            = {{"A ld -1", refused, negA, layB, layCD, layCD},
                                                  {"B ld -1", refused, layA, negB, layCD, layCD},
                                                  {"C ld -1", refused, layA, layB, negCD, layCD},
                                                  {"D ld -1", refused, layA, layB, layCD, negCD}};
        for(const Case& bad : heuristicCases)
        {
            count = -1;
            EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                          handle, desc, bad.a, bad.b, bad.c, bad.d, pref, 1, &result, &count),
                      bad.expected)
                << "heuristic, " << bad.name;
            EXPECT_EQ(count, 0) << "heuristic, " << bad.name;
        }

        float      alpha = 1.f, beta = 0.f;
        void*      fake = reinterpret_cast<void*>(0x1000);
        const Case emptyCases[]
            = {{"no groups", HIPBLAS_STATUS_SUCCESS, emptyA, emptyB, emptyCD, emptyCD},
               {"no groups, A ld -1", refused, emptyNegA, emptyB, emptyCD, emptyCD},
               {"no groups, B ld -1", refused, emptyA, emptyNegB, emptyCD, emptyCD},
               {"no groups, C ld -1", refused, emptyA, emptyB, emptyNegCD, emptyCD},
               {"no groups, D ld -1", refused, emptyA, emptyB, emptyCD, emptyNegCD}};
        for(const Case& call : emptyCases)
            EXPECT_EQ(hipblasLtMatmul(handle,
                                      desc,
                                      &alpha,
                                      fake,
                                      call.a,
                                      fake,
                                      call.b,
                                      &beta,
                                      fake,
                                      call.c,
                                      fake,
                                      call.d,
                                      nullptr,
                                      nullptr,
                                      0,
                                      nullptr),
                      call.expected)
                << "matmul, " << call.name;

        // A launched matmul with D's leading dimension of -1, after a control that must run.
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layA, layB, layCD, layCD, pref, 1, &result, &count),
                  HIPBLAS_STATUS_SUCCESS);
        if(count == 0)
            GTEST_SKIP() << "No grouped solution in the loaded library; the launched case did "
                            "not run";
        auto  buffer = [&](size_t n) { return keep(upload(std::vector<uint16_t>(n, 0))); };
        void *a = buffer(m), *b = buffer(1), *c = buffer(m), *d = buffer(m);
        auto  ptrs  = [&](void* p) { return keep(upload(std::vector<void*>{p})); };
        void *aPtrs = ptrs(a), *bPtrs = ptrs(b), *cPtrs = ptrs(c), *dPtrs = ptrs(d);
        void* ws     = allocWorkspace();
        auto  matmul = [&](hipblasLtMatrixLayout_t layD) {
            return hipblasLtMatmul(handle,
                                   desc,
                                   &alpha,
                                   aPtrs,
                                   layA,
                                   bPtrs,
                                   layB,
                                   &beta,
                                   cPtrs,
                                   layCD,
                                   dPtrs,
                                   layD,
                                   &result.algo,
                                   ws,
                                   kWorkspace,
                                   nullptr);
        };
        ASSERT_EQ(matmul(layCD), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(matmul(negCD), HIPBLAS_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    }

    // The kernel records take each group's sizes and leading dimensions as 32-bit unsigned
    // values, so a grouped layout's uniform rows, cols or leading dimension of 2^32 or more is
    // refused (ROCM-35597). The calls are refused before anything reads the sizes, so they
    // need no buffers and no grouped solution.
    TEST_F(GroupedMatmul, smoke_RejectsUniformSizesOf2To32)
    {
        constexpr uint64_t limit = uint64_t{1} << 32;
        constexpr uint64_t m     = 128;
        struct Shape
        {
            uint64_t rows;
            uint64_t cols;
            int64_t  ld;
        };
        // M = 128 and N = K = 1: A is M x K, B is K x N, C and D are M x N.
        const Shape       shapes[] = {{m, 1, m}, {1, 1, 1}, {m, 1, m}, {m, 1, m}};
        const char* const names[]  = {"A", "B", "C", "D"};
        enum Field
        {
            Rows,
            Cols,
            Ld
        };
        const char* const fieldNames[] = {"rows", "cols", "ld"};
        using Layouts                  = std::array<hipblasLtMatrixLayout_t, 4>;
        // A, B, C and D with groupCount groups, the one at index which with field set to value.
        auto layouts = [&](int groupCount, int which, Field field, uint64_t value) {
            Layouts l{};
            for(int i = 0; i < 4; i++)
            {
                Shape s = shapes[i];
                if(i == which && field == Rows)
                    s.rows = value;
                if(i == which && field == Cols)
                    s.cols = value;
                if(i == which && field == Ld)
                    s.ld = static_cast<int64_t>(value);
                l[i] = makeLayout(HIP_R_16F,
                                  groupCount,
                                  nullptr,
                                  nullptr,
                                  nullptr,
                                  HIPBLASLT_INTEGER_WIDTH_32,
                                  s.rows,
                                  s.cols);
                EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                              l[i], HIPBLASLT_MATRIX_LAYOUT_LD, &s.ld, sizeof(s.ld)),
                          HIPBLAS_STATUS_SUCCESS);
            }
            return l;
        };
        auto destroy = [](const Layouts& l) {
            for(auto x : l)
                hipblasLtMatrixLayoutDestroy(x);
        };

        hipblasLtMatmulDesc_t       desc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        ScopeExit                   cleanup{[&] {
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
        }};
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        uint64_t wsLimit = kWorkspace;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                  HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatmulHeuristicResult_t result{};
        int                              count     = 0;
        auto                             heuristic = [&](const Layouts& l) {
            count = -1;
            return hipblasLtMatmulAlgoGetHeuristic(
                handle, desc, l[0], l[1], l[2], l[3], pref, 1, &result, &count);
        };
        float alpha = 1.f, beta = 0.f;
        void* fake = reinterpret_cast<void*>(0x1000);
        // With no groups the matmul returns right after its checks, without an algo, pointers
        // or a launch.
        auto emptyMatmul = [&](const Layouts& l) {
            return hipblasLtMatmul(handle,
                                   desc,
                                   &alpha,
                                   fake,
                                   l[0],
                                   fake,
                                   l[1],
                                   &beta,
                                   fake,
                                   l[2],
                                   fake,
                                   l[3],
                                   nullptr,
                                   nullptr,
                                   0,
                                   nullptr);
        };

        Layouts valid = layouts(1, 0, Rows, m);
        EXPECT_EQ(heuristic(valid), HIPBLAS_STATUS_SUCCESS) << "heuristic, valid";
        destroy(valid);

        // 2^63 and above would also turn negative as int64_t.
        const std::pair<Field, uint64_t> tooLarge[]
            = {{Rows, limit},
               {Rows, uint64_t{1} << 63},
               {Rows, std::numeric_limits<uint64_t>::max()},
               {Cols, limit},
               {Cols, uint64_t{1} << 63},
               {Cols, std::numeric_limits<uint64_t>::max()},
               {Ld, limit},
               {Ld, uint64_t(std::numeric_limits<int64_t>::max())}};
        for(int which = 0; which < 4; which++)
        {
            for(const auto& [field, value] : tooLarge)
            {
                const std::string name = std::string(names[which]) + " " + fieldNames[field] + " "
                                         + std::to_string(value);
                Layouts one = layouts(1, which, field, value);
                EXPECT_EQ(heuristic(one), HIPBLAS_STATUS_INVALID_VALUE) << "heuristic, " << name;
                EXPECT_EQ(count, 0) << "heuristic, " << name;
                destroy(one);
                Layouts none = layouts(0, which, field, value);
                EXPECT_EQ(emptyMatmul(none), HIPBLAS_STATUS_INVALID_VALUE)
                    << "matmul, no groups, " << name;
                destroy(none);
            }
            for(Field field : {Rows, Cols, Ld})
            {
                Layouts none = layouts(0, which, field, limit - 1);
                EXPECT_EQ(emptyMatmul(none), HIPBLAS_STATUS_SUCCESS)
                    << "matmul, no groups, " << names[which] << " " << fieldNames[field]
                    << " 2^32 - 1";
                destroy(none);
            }
        }
    }

    // The host cannot check the per-group arrays, so a group whose size or leading dimension
    // does not fit a kernel record gets no tiles: its D is left unwritten, and the other
    // groups still run (ROCM-35597).
    void GroupedMatmul::checkSkipsOutOfRangeSizes(int32_t width)
    {
        constexpr hipDataType      type   = HIP_R_16F;
        constexpr int              bad    = 1;
        constexpr int64_t          wrap   = int64_t{1} << 32;
        const std::vector<int64_t> m      = {32, 16, 48};
        const std::vector<int64_t> n      = {16, 16, 8};
        const std::vector<int64_t> k      = {16, 16, 32};
        const int                  groups = int(m.size());
        std::mt19937               rng(35597);
        // A is transposed (K x M): on gfx950 the heuristic finds no NN grouped kernel when the
        // sizes come from per-group arrays.
        GroupedMatrix A, B, C, D;
        A.init(k, m, false, type, rng);
        B.init(k, n, false, type, rng);
        C.init(m, n, false, type, rng);
        D.init(m, n, false, type, rng);
        auto layA = makeLayout(type, groups, &A.rows, &A.cols, &A.ld, width);
        auto layB = makeLayout(type, groups, &B.rows, &B.cols, &B.ld, width);
        auto layC = makeLayout(type, groups, &C.rows, &C.cols, &C.ld, width);
        auto layD = makeLayout(type, groups, &D.rows, &D.cols, &D.ld, width);

        hipblasLtMatmulDesc_t       desc   = nullptr;
        hipblasLtMatmulPreference_t pref   = nullptr;
        hipStream_t                 stream = nullptr;
        ScopeExit                   cleanup{[&] {
            if(stream)
                static_cast<void>(hipStreamDestroy(stream));
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            for(auto l : {layA, layB, layC, layD})
                hipblasLtMatrixLayoutDestroy(l);
        }};
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const hipblasOperation_t opA = HIPBLAS_OP_T;
        ASSERT_EQ(
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
            HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        auto setPref = [&](hipblasLtMatmulPreferenceAttributes_t attr, auto v) {
            ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref, attr, &v, sizeof(v)),
                      HIPBLAS_STATUS_SUCCESS);
        };
        setPref(HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, uint64_t(kWorkspace));
        setPref(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT,
                *std::max_element(m.begin(), m.end()));
        setPref(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT,
                *std::max_element(n.begin(), n.end()));
        setPref(HIPBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM, int64_t(32));

        hipblasLtMatmulHeuristicResult_t result{};
        int                              count = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layA, layB, layC, layD, pref, 1, &result, &count),
                  HIPBLAS_STATUS_SUCCESS);
        if(count == 0)
            GTEST_SKIP() << "No grouped solution in the loaded library";
        void* ws    = allocWorkspace();
        float alpha = 2.f, beta = 1.f;
        ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
        auto matmul = [&] {
            return hipblasLtMatmul(handle,
                                   desc,
                                   &alpha,
                                   A.ptrArray,
                                   layA,
                                   B.ptrArray,
                                   layB,
                                   &beta,
                                   C.ptrArray,
                                   layC,
                                   D.ptrArray,
                                   layD,
                                   &result.algo,
                                   ws,
                                   kWorkspace,
                                   stream);
        };

        // Runs the matmul and expects every group but skipped (none if -1) to hold
        // alpha * A * B + beta * C, and nothing else in D to be written.
        auto matmulAndCheck = [&](int skipped) {
            D.resetToUnwritten();
            ASSERT_EQ(matmul(), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            std::vector<uint16_t> out(D.hostData.size());
            ASSERT_EQ(
                hipMemcpy(
                    out.data(), D.deviceData, out.size() * sizeof(uint16_t), hipMemcpyDeviceToHost),
                hipSuccess);
            std::vector<int64_t> written = m;
            for(int g = 0; g < groups; g++)
            {
                if(g == skipped)
                {
                    written[g] = 0;
                    continue;
                }
                int mismatches = 0;
                for(int64_t j = 0; j < n[g]; j++)
                    for(int64_t i = 0; i < m[g]; i++)
                    {
                        float acc = 0.f;
                        for(int64_t p = 0; p < k[g]; p++)
                            acc += A.at(type, g, p, i) * B.at(type, g, p, j);
                        float expect = alpha * acc + beta * C.at(type, g, i, j);
                        float got    = toFloat(type, out[D.offset[g] + size_t(j * D.ld[g] + i)]);
                        if(got != expect && mismatches++ < 5)
                            ADD_FAILURE() << "group " << g << ": D(" << i << "," << j
                                          << ") = " << got << ", expected " << expect;
                    }
                EXPECT_EQ(mismatches, 0) << "group " << g;
            }
            D.expectWrittenOnlyInside(out, written, n);
        };
        matmulAndCheck(-1);
        expectLaunchPath(handle, desc, stream, true, matmul);

        const auto rowsAttr = HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY;
        const auto colsAttr = HIPBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY;
        const auto ldAttr   = HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY;
        // Writes value into the bad group's entry of a layout's device array.
        auto write = [&](hipblasLtMatrixLayout_t          layout,
                         hipblasLtMatrixLayoutAttribute_t attr,
                         int64_t                          value) {
            void*  array   = nullptr;
            size_t written = 0;
            ASSERT_EQ(
                hipblasLtMatrixLayoutGetAttribute(layout, attr, &array, sizeof(array), &written),
                HIPBLAS_STATUS_SUCCESS);
            const int32_t narrow = int32_t(value);
            const bool    wide   = width == HIPBLASLT_INTEGER_WIDTH_64;
            ASSERT_EQ(hipMemcpy(static_cast<char*>(array) + bad * (wide ? 8 : 4),
                                wide ? static_cast<const void*>(&value) : &narrow,
                                wide ? 8 : 4,
                                hipMemcpyHostToDevice),
                      hipSuccess);
        };
        struct Edit
        {
            hipblasLtMatrixLayout_t          layout;
            hipblasLtMatrixLayoutAttribute_t attr;
            int64_t                          value;
        };
        std::vector<std::pair<const char*, std::vector<Edit>>> cases
            = {{"M -1", {{layA, colsAttr, -1}, {layC, rowsAttr, -1}, {layD, rowsAttr, -1}}},
               {"N -1", {{layB, colsAttr, -1}, {layC, colsAttr, -1}, {layD, colsAttr, -1}}},
               {"K -1", {{layA, rowsAttr, -1}, {layB, rowsAttr, -1}}},
               {"ld of A -1", {{layA, ldAttr, -1}}},
               {"ld of D -1", {{layD, ldAttr, -1}}}};
        // A value of 2^32 or more wraps, as a 32-bit value, to the group's real size.
        if(width == HIPBLASLT_INTEGER_WIDTH_64)
            cases.insert(
                cases.end(),
                {{"M + 2^32",
                  {{layA, colsAttr, m[bad] + wrap},
                   {layC, rowsAttr, m[bad] + wrap},
                   {layD, rowsAttr, m[bad] + wrap}}},
                 {"N + 2^32",
                  {{layB, colsAttr, n[bad] + wrap},
                   {layC, colsAttr, n[bad] + wrap},
                   {layD, colsAttr, n[bad] + wrap}}},
                 {"K + 2^32", {{layA, rowsAttr, k[bad] + wrap}, {layB, rowsAttr, k[bad] + wrap}}},
                 {"ld of A + 2^32", {{layA, ldAttr, A.ld[bad] + wrap}}},
                 {"ld of B + 2^32", {{layB, ldAttr, B.ld[bad] + wrap}}},
                 {"ld of C + 2^32", {{layC, ldAttr, C.ld[bad] + wrap}}},
                 {"ld of D + 2^32", {{layD, ldAttr, D.ld[bad] + wrap}}}});
        const std::pair<hipblasLtMatrixLayout_t, const GroupedMatrix*> matrices[]
            = {{layA, &A}, {layB, &B}, {layC, &C}, {layD, &D}};
        for(const auto& [name, edits] : cases)
        {
            SCOPED_TRACE(name);
            for(const Edit& e : edits)
                write(e.layout, e.attr, e.value);
            matmulAndCheck(bad);
            for(const auto& [layout, x] : matrices)
            {
                write(layout, rowsAttr, x->rows[bad]);
                write(layout, colsAttr, x->cols[bad]);
                write(layout, ldAttr, x->ld[bad]);
            }
        }
        matmulAndCheck(-1);
    }

    TEST_F(GroupedMatmul, smoke_SkipsGroupsWithOutOfRangeSizes)
    {
        checkSkipsOutOfRangeSizes(HIPBLASLT_INTEGER_WIDTH_64);
    }

    TEST_F(GroupedMatmul, smoke_SkipsGroupsWithNegative32BitSizes)
    {
        checkSkipsOutOfRangeSizes(HIPBLASLT_INTEGER_WIDTH_32);
    }

    // No GPU work: unsupported layouts, descriptors and calls are rejected before a kernel
    // is selected or launched.
    TEST_F(GroupedMatmul, smoke_RejectsUnsupportedSetups)
    {
        auto fixedLayout = [&](hipDataType type, int groupCount) {
            return makeLayout(
                type, groupCount, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 8, 8);
        };
        auto    lay      = fixedLayout(HIP_R_16F, 3);
        auto    layF32   = fixedLayout(HIP_R_32F, 3);
        auto    layRow   = fixedLayout(HIP_R_16F, 3);
        auto    layEmpty = fixedLayout(HIP_R_16F, 0);
        int32_t order    = HIPBLASLT_ORDER_ROW;
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      layRow, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
                  HIPBLAS_STATUS_SUCCESS);

        auto makePref = [](uint64_t wsLimit) {
            hipblasLtMatmulPreference_t p = nullptr;
            EXPECT_EQ(hipblasLtMatmulPreferenceCreate(&p), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                          p, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                      HIPBLAS_STATUS_SUCCESS);
            return p;
        };
        auto pref     = makePref(kWorkspace);
        auto tinyPref = makePref(16);

        std::vector<hipblasLtMatmulDesc_t> descs;
        auto makeDesc = [&](hipblasComputeType_t compute, hipDataType scaleType) {
            hipblasLtMatmulDesc_t d = nullptr;
            EXPECT_EQ(hipblasLtMatmulDescCreate(&d, compute, scaleType), HIPBLAS_STATUS_SUCCESS);
            descs.push_back(d);
            return d;
        };
        hipblasLtMatmulHeuristicResult_t result{};
        int                              count     = 0;
        auto                             heuristic = [&](hipblasLtMatmulDesc_t       d,
                             hipblasLtMatrixLayout_t     a,
                             hipblasLtMatrixLayout_t     c,
                             hipblasLtMatrixLayout_t     dl,
                             hipblasLtMatmulPreference_t p) {
            return hipblasLtMatmulAlgoGetHeuristic(handle, d, a, a, c, dl, p, 1, &result, &count);
        };

        auto desc = makeDesc(HIPBLAS_COMPUTE_32F, HIP_R_32F);
        // Row-major layouts.
        EXPECT_EQ(heuristic(desc, layRow, lay, lay, pref), HIPBLAS_STATUS_INVALID_VALUE);
        // C and D types differ.
        EXPECT_NE(heuristic(desc, lay, layF32, lay, pref), HIPBLAS_STATUS_SUCCESS);
        // No groups.
        EXPECT_EQ(heuristic(desc, layEmpty, layEmpty, layEmpty, pref),
                  HIPBLAS_STATUS_INVALID_VALUE);
        // A scale type other than FP32.
        EXPECT_EQ(heuristic(makeDesc(HIPBLAS_COMPUTE_16F, HIP_R_16F), lay, lay, lay, pref),
                  HIPBLAS_STATUS_INVALID_VALUE);
        // An epilogue.
        auto                epiDesc = makeDesc(HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasLtEpilogue_t relu    = HIPBLASLT_EPILOGUE_RELU;
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      epiDesc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &relu, sizeof(relu)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(epiDesc, lay, lay, lay, pref), HIPBLAS_STATUS_INVALID_VALUE);
        // A pointer mode other than host or device.
        auto                   vecDesc = makeDesc(HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasLtPointerMode_t vecMode = HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      vecDesc, HIPBLASLT_MATMUL_DESC_POINTER_MODE, &vecMode, sizeof(vecMode)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(vecDesc, lay, lay, lay, pref), HIPBLAS_STATUS_INVALID_VALUE);
        // Per-group alpha in host pointer mode.
        auto    strideDesc = makeDesc(HIPBLAS_COMPUTE_32F, HIP_R_32F);
        int64_t stride     = 1;
        EXPECT_EQ(
            hipblasLtMatmulDescSetAttribute(
                strideDesc, HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE, &stride, sizeof(stride)),
            HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(strideDesc, lay, lay, lay, pref), HIPBLAS_STATUS_INVALID_VALUE);
        // A workspace limit below the record space returns no algo rather than an error.
        EXPECT_EQ(heuristic(desc, lay, lay, lay, tinyPref), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(count, 0);

        // The heuristic above recorded the hints on desc, so hipblasLtMatmul gets past them.
        float                 alpha = 1.f, beta = 0.f;
        void*                 fake = reinterpret_cast<void*>(0x1000);
        hipblasLtMatmulAlgo_t algo{};
        auto matmul = [&](hipblasLtMatrixLayout_t l, const void* a, void* workspace) {
            return hipblasLtMatmul(handle,
                                   desc,
                                   &alpha,
                                   a,
                                   l,
                                   fake,
                                   l,
                                   &beta,
                                   fake,
                                   l,
                                   fake,
                                   l,
                                   &algo,
                                   workspace,
                                   kWorkspace,
                                   nullptr);
        };
        // No groups is a no-op, even without data pointers.
        EXPECT_EQ(matmul(layEmpty, nullptr, nullptr), HIPBLAS_STATUS_SUCCESS);
        // A null data pointer.
        EXPECT_EQ(matmul(lay, nullptr, fake), HIPBLAS_STATUS_INVALID_VALUE);
        // No workspace for the records.
        EXPECT_EQ(matmul(lay, fake, nullptr), HIPBLAS_STATUS_INVALID_VALUE);

        for(auto d : descs)
            hipblasLtMatmulDescDestroy(d);
        hipblasLtMatmulPreferenceDestroy(pref);
        hipblasLtMatmulPreferenceDestroy(tinyPref);
        for(auto l : {lay, layF32, layRow, layEmpty})
            hipblasLtMatrixLayoutDestroy(l);
    }

    // Grouped attributes reject buffers too small for their values.
    TEST_F(GroupedMatmul, smoke_AttributeBufferSizes)
    {
        EXPECT_EQ(
            hipblasLtGroupedMatrixLayoutCreate(nullptr, HIP_R_16F, 2, nullptr, nullptr, nullptr),
            HIPBLAS_STATUS_INVALID_VALUE);

        hipblasLtMatrixLayout_t layout = nullptr;
        ASSERT_EQ(
            hipblasLtGroupedMatrixLayoutCreate(&layout, HIP_R_16F, 2, nullptr, nullptr, nullptr),
            HIPBLAS_STATUS_SUCCESS);
        const void* array   = reinterpret_cast<const void*>(0x1234);
        const void* back    = nullptr;
        int32_t     width   = HIPBLASLT_INTEGER_WIDTH_32;
        size_t      written = 0;
        for(auto attr :
            {HIPBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY, HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY})
        {
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(layout, attr, &array, sizeof(array)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(
                hipblasLtMatrixLayoutGetAttribute(layout, attr, &back, sizeof(back), &written),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(back, array);
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(layout, attr, &array, 4),
                      HIPBLAS_STATUS_INVALID_VALUE);
            EXPECT_EQ(hipblasLtMatrixLayoutGetAttribute(layout, attr, &back, 4, &written),
                      HIPBLAS_STATUS_INVALID_VALUE);
        }
        const auto widthAttr = HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH;
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(layout, widthAttr, &width, 2),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtMatrixLayoutGetAttribute(layout, widthAttr, &width, 2, &written),
                  HIPBLAS_STATUS_INVALID_VALUE);
        hipblasLtMatrixLayoutDestroy(layout);

        // The integer widths apply only to grouped layouts.
        hipblasLtMatrixLayout_t regular = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&regular, HIP_R_16F, 8, 8, 8),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(regular, widthAttr, &width, sizeof(width)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        hipblasLtMatrixLayoutDestroy(regular);

        hipblasLtMatmulDesc_t desc = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        int64_t stride = 1;
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE, &stride, 4),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE, &stride, 4, &written),
                  HIPBLAS_STATUS_INVALID_VALUE);
        hipblasLtMatmulDescDestroy(desc);

        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        int64_t hint = 64;
        for(auto attr : {HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS,
                         HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS,
                         HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT})
        {
            EXPECT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref, attr, &hint, sizeof(hint)),
                      HIPBLAS_STATUS_SUCCESS);
            int64_t out = 0;
            EXPECT_EQ(
                hipblasLtMatmulPreferenceGetAttribute(pref, attr, &out, sizeof(out), &written),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(out, hint);
            EXPECT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref, attr, &hint, 4),
                      HIPBLAS_STATUS_INVALID_VALUE);
            EXPECT_EQ(hipblasLtMatmulPreferenceGetAttribute(pref, attr, &out, 4, &written),
                      HIPBLAS_STATUS_INVALID_VALUE);
        }
        hipblasLtMatmulPreferenceDestroy(pref);
    }

    // No GPU work: MX calls hipblasLtMatmul rejects before it runs anything.
    TEST_F(GroupedMatmul, smoke_RejectsInvalidMXMatmul)
    {
        auto layK64 = makeLayout(
            HIP_R_8F_E4M3, 3, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 64, 8);
        auto layOut = makeLayout(
            HIP_R_16BF, 3, nullptr, nullptr, nullptr, HIPBLASLT_INTEGER_WIDTH_32, 8, 8);
        hipblasLtMatmulDesc_t       desc = makeTNDesc(HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        uint64_t wsLimit = kWorkspace;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                  HIPBLAS_STATUS_SUCCESS);
        // Records the hints on desc whether or not an MX kernel exists.
        hipblasLtMatmulHeuristicResult_t result{};
        int                              count = 0;
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, layK64, layK64, layOut, layOut, pref, 1, &result, &count),
                  HIPBLAS_STATUS_SUCCESS);

        float                 alpha = 1.f, beta = 0.f;
        void*                 fake = reinterpret_cast<void*>(0x1000);
        hipblasLtMatmulAlgo_t algo{};
        auto                  matmul = [&]() {
            return hipblasLtMatmul(handle,
                                   desc,
                                   &alpha,
                                   fake,
                                   layK64,
                                   fake,
                                   layK64,
                                   &beta,
                                   fake,
                                   layOut,
                                   fake,
                                   layOut,
                                   &algo,
                                   fake,
                                   kWorkspace,
                                   nullptr);
        };
        // No scale pointer arrays.
        EXPECT_EQ(matmul(), HIPBLAS_STATUS_INVALID_VALUE);
        // An algo that names no solution, so its scale layout is unknown.
        for(auto attr :
            {HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER})
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(desc, attr, &fake, sizeof(fake)),
                      HIPBLAS_STATUS_SUCCESS);
        int32_t noSolution = -1;
        std::memcpy(algo.data, &noSolution, sizeof(noSolution));
        EXPECT_EQ(matmul(), HIPBLAS_STATUS_INVALID_VALUE);

        hipblasLtMatmulPreferenceDestroy(pref);
        hipblasLtMatmulDescDestroy(desc);
        for(auto l : {layK64, layOut})
            hipblasLtMatrixLayoutDestroy(l);
    }
} // namespace
