// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Numeric tests for the uniform summation order mode
// (HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT).
//
// Every case builds a column-major GEMM (fp32 NN unless the problem says
// otherwise) whose A holds one identical K-vector in every row, so D is
// mathematically row-invariant and any bitwise difference between two rows of
// D is purely an artifact of the reduction order the kernel used. Rows are
// compared bit for bit, never with a tolerance, and a case only claims the
// guarantee for an algorithm shown, in that same run, to produce differing rows
// with the mode off; otherwise it skips with a diagnostic rather than reporting
// a green result it did not earn. The split dynamic StreamK cases are the
// exception: the mode leaves their split and its part order unchanged, so there
// is no mode-off control, and each instead confirms from the launch arguments
// that its run split the tiles.
//
// The suite name carries the "pre_checkin" token on purpose:
// clients/tests/test_categories.yaml selects by loose substring on the category
// token the YAML data layer prepends to parameterized test names, and a plain
// gtest suite has no such token, so it would be invisible to every ctest preset.

#include <gtest/gtest.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>
#include <roc/hostnumerics/amd_gpu_layout/mx.hpp>
#include <roc/hostnumerics/generation.hpp>

// hipblaslt-test links roc::tensilelite-host (through hipblaslt-clients-common),
// so the solution metadata the launch gate reasons from is available here even
// though libhipblaslt.so exports none of it. caching_library_gtest.cpp relies on
// the same property; see its header comment for why white-box coverage lives in
// this binary rather than in the tensilelite-tests suite, which CI never builds.
#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/LocalKernelIndex.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <origami/hardware.hpp>
#include <origami/streamk.hpp>

#include "mx_tile128x4.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <ios>
#include <iterator>
#include <map>
#include <memory>
#include <ostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};
} // namespace

// Scale bytes of one MXFP8 operand in the pre-swizzled 32-block E8M0 format,
// padded as clients/common/include/hipblaslt_datatype2string.hpp
// scaleBufferSize does: K blocks to a multiple of 8, the free extent to a
// multiple of 32.
static size_t mxScaleBytes(int64_t k, int64_t freeExtent)
{
    const size_t kBlocks = static_cast<size_t>((k + 31) / 32 + 7) / 8 * 8;
    const size_t padded  = static_cast<size_t>((freeExtent + 31) / 32) * 32;
    return kBlocks * padded;
}

namespace
{
    constexpr size_t kWorkspaceBytes = 256ull * 1024 * 1024;

    // Without a cap the candidate loop runs for minutes without adding
    // coverage. Split so no single source of candidates can consume the whole
    // budget, and weighted towards the sweep because only a minority of the
    // candidates that witness the bug are repaired by the StaggerU clamp rather
    // than refused by the launch gate.
    constexpr size_t kMaxHeuristicCandidates = 4;
    constexpr size_t kMaxSweepCandidates     = 30;
    // Split dynamic StreamK solutions run per case.
    constexpr size_t kMaxDynamicSplitCandidates = 8;
    constexpr uint64_t kOperandASeedOffset        = 0;
    constexpr uint64_t kOperandBSeedOffset        = 1;
    constexpr uint64_t kOperandLargeSeedOffset    = 2;

    bool gpuAvailable()
    {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    std::string gpuArchName()
    {
        hipDeviceProp_t props{};
        int             device = 0;
        if(hipGetDevice(&device) != hipSuccess
           || hipGetDeviceProperties(&props, device) != hipSuccess)
            return "unknown";
        return props.gcnArchName;
    }

    using ContractionLibrary
        = TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>;

    // The two fields the launch gate reasons from when it decides whether the
    // StaggerU clamp can reach a kernel.
    struct SolutionStagger
    {
        bool   clampCanReach = false;
        size_t staggerU      = 0;
    };

    // rocblaslt_find_library_relative_path has hidden visibility, so its probe
    // order for the Tensile library root is mirrored rather than called.
    std::vector<std::filesystem::path> libraryRootCandidates()
    {
        std::vector<std::filesystem::path> roots;

        if(const char* env = std::getenv("HIPBLASLT_TENSILE_LIBPATH"))
            roots.emplace_back(env);

        auto appendRootsFromBinary = [&](const std::filesystem::path& binary) {
            std::error_code       ec;
            std::filesystem::path resolved = std::filesystem::weakly_canonical(binary, ec);
            if(ec)
                resolved = binary;
            const std::filesystem::path libDir = resolved.parent_path();
            roots.push_back(libDir / "hipblaslt" / "library");
            roots.push_back(libDir.parent_path() / "Tensile" / "library");
            roots.push_back(libDir / "library");
        };

#ifdef _WIN32
        // hipblaslt-test links the DLL, so the loaded module is the runtime
        // probe root. Taking &hipblasLtCreate would hit this binary's import
        // thunk instead of libhipblaslt.dll.
        HMODULE hModule = GetModuleHandleA("libhipblaslt.dll");
        if(hModule == nullptr)
            hModule = GetModuleHandleA("hipblaslt.dll");
        if(hModule != nullptr)
        {
            std::string raw(MAX_PATH, '\0');
            for(;;)
            {
                DWORD n = GetModuleFileNameA(
                    hModule, raw.data(), static_cast<DWORD>(raw.size()));
                if(n == 0)
                    break;
                if(n < raw.size())
                {
                    raw.resize(n);
                    appendRootsFromBinary(raw);
                    break;
                }
                raw.assign(raw.size() * 2, '\0');
            }
        }
#else
        // Taking &hipblasLtCreate here would yield this binary's PLT stub, which
        // dladdr resolves to the test executable rather than to the library.
        // dlsym returns the definition itself, so its directory is the one the
        // runtime probes from.
        Dl_info info{};
        void*   entry = dlsym(RTLD_DEFAULT, "hipblasLtCreate");
        if(entry != nullptr && dladdr(entry, &info) != 0 && info.dli_fname != nullptr)
            appendRootsFromBinary(info.dli_fname);
#endif

        return roots;
    }

    // The lazy master library the runtime loads, opened here for its metadata
    // alone: getSolutionByIndex pulls in a placeholder's .dat on demand and
    // never touches the code objects. Empty return leaves reason populated with
    // every path tried.
    std::shared_ptr<ContractionLibrary> masterLibrary(std::string& reason)
    {
        static std::string                         failure;
        static std::shared_ptr<ContractionLibrary> library = [] {
            // gcnArchName carries feature suffixes ("gfx942:sramecc+:xnack-")
            // that never appear in the library filename.
            const std::string arch      = gpuArchName();
            const std::string processor = arch.substr(0, arch.find(':'));

            std::string tried;
            for(const auto& root : libraryRootCandidates())
            {
                // Always the logical single-extension name: the loader resolves
                // the shipped ".dat.zlib" by appending the suffix itself.
                const std::filesystem::path logical
                    = root / processor / ("TensileLibrary_lazy_" + processor + ".dat");
                tried += (tried.empty() ? "" : ", ") + logical.string();

                if(!std::filesystem::exists(logical)
                   && !std::filesystem::exists(logical.string() + ".zlib"))
                    continue;

                auto loaded
                    = TensileLite::LoadLibraryFile<TensileLite::ContractionProblemGemm>(
                        logical.string());
                auto master = std::dynamic_pointer_cast<ContractionLibrary>(loaded);
                if(master && master->initLibraryMapping(logical.string()))
                    return master;
            }

            failure = "no Tensile library found for " + processor + "; tried " + tried;
            return std::shared_ptr<ContractionLibrary>();
        }();

        reason = failure;
        return library;
    }

    // The TensileLite view of the current device, shared by every white-box
    // helper below. Null when there is no GPU or it cannot be described.
    std::shared_ptr<TensileLite::Hardware> currentHardware()
    {
        static std::shared_ptr<TensileLite::Hardware> hardware
            = TensileLite::hip::GetCurrentDevice();
        return hardware;
    }

    // The CU count library logic is selected by, or 0 when the device cannot
    // be described.
    int currentCUCount()
    {
        const auto* gpu = dynamic_cast<const TensileLite::AMDGPU*>(currentHardware().get());
        return gpu != nullptr ? gpu->computeUnitCount : 0;
    }

    // The solution record behind an enumerated algorithm, or null with a
    // populated reason. This is metadata only: getSolutionByIndex pulls in a
    // placeholder's .dat on demand and never touches the code objects.
    std::shared_ptr<TensileLite::ContractionSolution> solutionForAlgo(
        const hipblasLtMatmulHeuristicResult_t& candidate, std::string& reason)
    {
        auto library = masterLibrary(reason);
        if(!library)
            return nullptr;

        auto hardware = currentHardware();
        if(!hardware)
        {
            reason = "could not describe the current device to TensileLite";
            return nullptr;
        }

        hipblasLtMatmulAlgo_t algo  = candidate.algo;
        const int             index = hipblaslt_ext::getIndexFromAlgo(algo);

        auto solution = library->getSolutionByIndex(*hardware, index);
        if(!solution)
            reason = "solution index " + std::to_string(index)
                     + " is enumerable but absent from the loaded library";
        return solution;
    }

    // The dynamic StreamK split the GEMM kernel of this launch is passed, read
    // from the kernel arguments solve() packs: SKTiles with the Hybrid slot bits
    // masked off, SKSplit, and the parallel-reduction bit.
    struct LaunchedSplit
    {
        uint32_t tiles    = 0;
        uint32_t split    = 0;
        bool     parallel = false;
    };

    bool launchedDynamicSplit(TensileLite::ContractionSolution&          solution,
                              const TensileLite::ContractionProblemGemm& tensile,
                              const TensileLite::Hardware&               hardware,
                              LaunchedSplit&                             out,
                              std::string&                               reason)
    {
        // Name the arguments for this solve() alone; the library's solution is
        // not copyable, so restore its flag afterwards.
        struct NamedArguments
        {
            TensileLite::ContractionSolution& solution;
            const bool                        previous = solution.kernelArgsLog;
            ~NamedArguments()
            {
                solution.kernelArgsLog = previous;
            }
        } named{solution};
        solution.kernelArgsLog = true;

        // Dummy addresses: solve() only stores pointers into the kernel argument
        // block, it never dereferences them.
        void* const                    fake = reinterpret_cast<void*>(0x1000);
        TensileLite::ContractionInputs inputs;
        inputs.a             = fake;
        inputs.b             = fake;
        inputs.c             = fake;
        inputs.d             = fake;
        inputs.ws            = fake;
        inputs.Synchronizer  = fake;
        inputs.alpha         = static_cast<float>(1);
        inputs.beta          = static_cast<float>(0);
        inputs.workspaceSize = tensile.workspaceSize();

        std::vector<TensileLite::KernelInvocation> invocations;
        try
        {
            invocations = solution.solve(tensile, inputs, hardware);
        }
        catch(const std::exception& e)
        {
            reason = std::string("solve() threw: ") + e.what();
            return false;
        }
        if(invocations.empty())
        {
            reason = "solve() returned no kernel";
            return false;
        }

        const auto& args = invocations.front().args;
        auto        word = [&args](const char* name, uint32_t& value) {
            TensileLite::KernelArguments::const_iterator it(args, name);
            if(it == args.end() || it->second != sizeof(value))
                return false;
            std::memcpy(&value, it->first, sizeof(value));
            return true;
        };
        uint32_t   packed = 0;
        const bool hybrid = word("SKTiles|ModeBit", packed);
        if(!(hybrid || word("SKTiles", packed)) || !word("SKSplit", out.split))
        {
            reason = "the launch carries no dynamic StreamK split arguments";
            return false;
        }
        using Bits   = TensileLite::StreamK::Slot2Bits;
        out.tiles    = packed & ~Bits::TileReservedMask;
        out.parallel = hybrid && (packed & Bits::DynamicParallelReductionBit) != 0;
        return true;
    }

    bool staggerMetadata(const hipblasLtMatmulHeuristicResult_t& candidate,
                         SolutionStagger&                        out,
                         std::string&                            reason)
    {
        auto solution = solutionForAlgo(candidate, reason);
        if(!solution)
            return false;

        out.clampCanReach = solution->internalArgsSupport.staggerU;
        out.staggerU      = solution->sizeMapping.staggerU;
        return true;
    }

    // The A/B storage type is a parameter because the only shipped shape known
    // to reach the newly admitted StreamK split regime through a public API
    // attribute is a bf16-in / f32-out entry; every pre-existing case stays on
    // the fp32 default.
    struct Problem
    {
        int64_t     m;
        int64_t     n;
        int64_t     k;
        hipDataType abType = HIP_R_32F;
        // HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET; 0 leaves the attribute unset.
        int32_t smCountTarget = 0;
        // When true, request HIPBLASLT_EPILOGUE_BIAS with a constant bias vector
        // of length m and type biasType. Needed to select the gfx942 GridBased
        // Bias exact size that reaches the newly admitted Stream-K split (report 09).
        bool useBias = false;
        // HIPBLAS_OP_T stores A as k x m (lda = k), the layout the gfx950
        // skinny custom kernels take.
        hipblasOperation_t transA = HIPBLAS_OP_N;
        // The type of C and D. The skinny bf16 and f16 custom kernels write D
        // in A's type. HIP_R_8F_E4M3 for abType runs an MXFP8 GEMM with
        // pre-swizzled E8M0 block scales, or with scaleAB one with scalar A and
        // B scales, and takes a 16-bit dType.
        hipDataType dType = HIP_R_32F;
        // HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT; -1 leaves the
        // attribute unset.
        int32_t streamKTileScheduling = -1;
        // The bias vector's type with useBias. The skinny custom kernels add a
        // bias of D's type.
        hipDataType biasType = HIP_R_32F;
        // Neither 1 nor a power of two, alpha times the dot product rounds, so
        // an epilogue that fuses it with the bias in some rows only shows.
        float alpha = 1.0f;
        // Scalar A and B scales for FP8 A and B, in place of MX block scales.
        bool scaleAB = false;
    };

    roc::hostnumerics::ScalarType hostnumericsOperandType(hipDataType type)
    {
        switch(type)
        {
        case HIP_R_32F:
            return roc::hostnumerics::ScalarType::Float32;
        case HIP_R_16F:
            return roc::hostnumerics::ScalarType::Float16;
        case HIP_R_16BF:
            return roc::hostnumerics::ScalarType::BFloat16;
        case HIP_R_8F_E4M3:
            return roc::hostnumerics::ScalarType::Float8E4M3;
        default:
            throw std::invalid_argument(
                "Row-uniformity operands must be FP32, FP16, BF16 or FP8 E4M3");
        }
    }

    size_t encodedElementBytes(hipDataType type)
    {
        const auto& info = roc::hostnumerics::scalarTypeInfo(hostnumericsOperandType(type));
        if(info.storageBits % 8 != 0)
            throw std::invalid_argument("Row-uniformity operands must be byte-addressable");
        return info.storageBits / 8;
    }

    // Wide dynamic range, mixed sign, non-dyadic. The rand_int fill hipBLASLt
    // uses by default produces fp32 values in [-2,2], which sum exactly, so
    // every summation order would agree and these tests would pass against a
    // completely broken implementation. FP32 is the source encoding even for
    // BF16 operands, so BF16 takes the same generate-then-round path as before.
    // Magnitudes land in [2^-12, 2^13] after rounding: with K up to 12288 the
    // largest possible accumulator stays far below FLT_MAX and the smallest
    // product far above the smallest normal, so neither overflow nor denormal
    // flush can occur.
    // Random sign and mantissa, with a uniformly drawn exponent in [lower, upper].
    roc::hostnumerics::Tensor generateOperand(
        hipDataType type, size_t elementCount, uint64_t seed, int lowerExponent, int upperExponent)
    {
        using namespace roc::hostnumerics;
        const auto recipe = GenerationRecipe::realOnly(
            GenerationRecipe::randomEncodedExponent({.lowerUnbiasedExponent = lowerExponent,
                                                     .upperUnbiasedExponent = upperExponent,
                                                     .sourceType            = ScalarType::Float32}),
            seed);
        return generate(hostnumericsOperandType(type),
                        Shape{elementCount},
                        recipe,
                        roc::hostnumerics::Permutation::identity(1));
    }

    roc::hostnumerics::Tensor
        generateWideRangeOperand(hipDataType type, size_t elementCount, uint64_t seed)
    {
        return generateOperand(type, elementCount, seed, -12, 12);
    }

    // The large values of the cancelling fill used with E4M3 A and B, whose maximum is 448:
    // 32 * {8, ..., 14} = ldexp(1 + i / 8, 8), which E4M3 holds exactly.
    roc::hostnumerics::Tensor generateLargeE4m3Operand(size_t elementCount, uint64_t seed)
    {
        using namespace roc::hostnumerics;
        const auto recipe
            = GenerationRecipe::realOnly(GenerationRecipe::uniformInteger({.lower = 8, .upper = 14})
                                             .withAffineValueMapping({.scale = 32.0}),
                                         seed);
        return generate(ScalarType::Float8E4M3,
                        Shape{elementCount},
                        recipe,
                        roc::hostnumerics::Permutation::identity(1));
    }

    bool hasOrderSensitiveColumn(const Problem&                   problem,
                                 const roc::hostnumerics::Tensor& aVector,
                                 const roc::hostnumerics::Tensor& b)
    {
        for(int64_t col = 0; col < problem.n; ++col)
        {
            const size_t columnOffset = static_cast<size_t>(col * problem.k);
            auto         product      = [&](int64_t idx) {
                const size_t k = static_cast<size_t>(idx);
                return aVector.loadAs<float>({k}, truncateAndWrap)
                       * b.loadAs<float>({columnOffset + k}, truncateAndWrap);
            };

            float forward = 0.0f;
            for(int64_t idx = 0; idx < problem.k; ++idx)
                forward += product(idx);

            float reverse = 0.0f;
            for(int64_t idx = problem.k - 1; idx >= 0; --idx)
                reverse += product(idx);

            if(problem.dType == HIP_R_32F)
            {
                if(std::memcmp(&forward, &reverse, sizeof(float)) != 0)
                    return true;
                continue;
            }

            // The skinny kernels also split K over 64 lanes. Compare all three
            // orders after rounding to the 16-bit output type.
            float strided = 0.0f;
            for(int64_t lane = 0; lane < 64; ++lane)
            {
                float part = 0.0f;
                for(int64_t idx = lane; idx < problem.k; idx += 64)
                    part += product(idx);
                strided += part;
            }
            const std::array<float, 3> sums{forward, reverse, strided};
            const auto                 held = roc::hostnumerics::Tensor::copyValuesWithConversion(
                hostnumericsOperandType(problem.dType),
                roc::hostnumerics::Shape{sums.size()},
                std::span<const float>(sums),
                truncateAndWrap);
            const auto bytes = held.rawEncodedBackingStorage();
            const auto size  = encodedElementBytes(problem.dType);
            if(std::memcmp(bytes.data(), bytes.data() + size, size) != 0
               || std::memcmp(bytes.data(), bytes.data() + 2 * size, size) != 0)
                return true;
        }
        return false;
    }

    TEST(RowUniformityData_pre_checkin, LaterColumnCanExposeSummationOrder)
    {
        using namespace roc::hostnumerics;
        Problem                    problem{1, 2, 3};
        const std::array<float, 3> ones{1, 1, 1};
        const auto                 a = Tensor::copyNativeStorage(std::span<const float>(ones));
        const std::array<float, 6> values{1, 1, 1, 0x1p25f, -0x1p25f, 1};

        // The first column sums to three in any order. The second sums to one
        // forwards and zero backwards. Both results are representable in BF16.
        for(const auto dType : {HIP_R_32F, HIP_R_16BF})
        {
            problem.dType = dType;
            auto b        = Tensor::copyNativeStorage(std::span<const float>(values));
            EXPECT_TRUE(hasOrderSensitiveColumn(problem, a, b));
            b.storeFrom({5}, 0.0f, truncateAndWrap);
            EXPECT_FALSE(hasOrderSensitiveColumn(problem, a, b));
        }
    }

    TEST(RowUniformityData_pre_checkin, SharedGenerationAndTensorCodecDefineOperands)
    {
        constexpr size_t   elementCount = 4096;
        constexpr uint64_t seed         = 0x52755f31u;

        const auto checkType = [&](hipDataType type) {
            const auto sameStorage = [](const auto& left, const auto& right) {
                const auto leftStorage  = left.rawEncodedBackingStorage();
                const auto rightStorage = right.rawEncodedBackingStorage();
                return leftStorage.size() == rightStorage.size()
                       && std::equal(leftStorage.begin(), leftStorage.end(), rightStorage.begin());
            };
            const auto a = generateWideRangeOperand(type, elementCount, seed + kOperandASeedOffset);
            const auto aRepeat
                = generateWideRangeOperand(type, elementCount, seed + kOperandASeedOffset);
            const auto b = generateWideRangeOperand(type, elementCount, seed + kOperandBSeedOffset);

            EXPECT_TRUE(sameStorage(a, aRepeat));
            EXPECT_FALSE(sameStorage(a, b));

            const auto decoded
                = a.copyConvertedTo(roc::hostnumerics::ScalarType::Float32, truncateAndWrap);
            const auto roundTrip
                = decoded.copyConvertedTo(hostnumericsOperandType(type), truncateAndWrap);
            EXPECT_TRUE(sameStorage(a, roundTrip));

            EXPECT_TRUE(hasOrderSensitiveColumn({1, 1, elementCount}, a, b))
                << "The generated " << roc::hostnumerics::scalarTypeName(a.type())
                << " sample does not expose summation-order changes";
        };

        checkType(HIP_R_32F);
        checkType(HIP_R_16BF);
    }

    // Owns every device and host resource for one problem size and can replay
    // the same GEMM with an arbitrary algorithm and mode setting.
    class RowUniformityHarness
    {
    public:
        explicit RowUniformityHarness(const Problem& problem)
            : m_problem(problem)
        {
        }

        ~RowUniformityHarness()
        {
            if(m_desc)
                hipblasLtMatmulDescDestroy(m_desc);
            if(m_layoutD)
                hipblasLtMatrixLayoutDestroy(m_layoutD);
            if(m_layoutB)
                hipblasLtMatrixLayoutDestroy(m_layoutB);
            if(m_layoutA)
                hipblasLtMatrixLayoutDestroy(m_layoutA);
            static_cast<void>(hipFree(m_deviceWorkspace));
            static_cast<void>(hipFree(m_deviceScales));
            static_cast<void>(hipFree(m_deviceScaleB));
            static_cast<void>(hipFree(m_deviceScaleA));
            static_cast<void>(hipFree(m_deviceBias));
            static_cast<void>(hipFree(m_deviceD));
            static_cast<void>(hipFree(m_deviceB));
            static_cast<void>(hipFree(m_deviceA));
            if(m_stream)
                static_cast<void>(hipStreamDestroy(m_stream));
            if(m_handle)
                hipblasLtDestroy(m_handle);
        }

        RowUniformityHarness(const RowUniformityHarness&)            = delete;
        RowUniformityHarness& operator=(const RowUniformityHarness&) = delete;

        // Returns false with a populated skipReason when the environment cannot
        // host the problem; other failures are reported through gtest directly
        // and leave skipReason empty.
        bool setUp(std::string& skipReason)
        {
            const int64_t m = m_problem.m;
            const int64_t n = m_problem.n;
            const int64_t k = m_problem.k;

            if(hipblasLtCreate(&m_handle) != HIPBLAS_STATUS_SUCCESS
               || hipStreamCreate(&m_stream) != hipSuccess)
            {
                skipReason = "hipblasLt handle or stream creation failed";
                return false;
            }

            const size_t abBytes = encodedElementBytes(m_problem.abType);
            const size_t dBytes  = encodedElementBytes(m_problem.dType);
            if(hipMalloc(&m_deviceA, static_cast<size_t>(m * k) * abBytes) != hipSuccess
               || hipMalloc(&m_deviceB, static_cast<size_t>(k * n) * abBytes) != hipSuccess
               || hipMalloc(&m_deviceD, static_cast<size_t>(m * n) * dBytes) != hipSuccess
               || hipMalloc(&m_deviceWorkspace, kWorkspaceBytes) != hipSuccess)
            {
                skipReason = "hipMalloc failed: not enough device memory for " + std::to_string(m)
                             + "x" + std::to_string(n) + "x" + std::to_string(k)
                             + " plus workspace";
                return false;
            }

            if(m_problem.useBias
               && hipMalloc(&m_deviceBias,
                            static_cast<size_t>(m) * encodedElementBytes(m_problem.biasType))
                      != hipSuccess)
            {
                skipReason = "hipMalloc failed for bias vector of length " + std::to_string(m);
                return false;
            }

            if(!uploadOperands(skipReason))
                return false;

            m_hostD.resize(static_cast<size_t>(m * n) * dBytes);

            const bool transA = m_problem.transA == HIPBLAS_OP_T;
            if(hipblasLtMatrixLayoutCreate(
                   &m_layoutA, m_problem.abType, transA ? k : m, transA ? m : k, transA ? k : m)
                   != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&m_layoutB, m_problem.abType, k, n, k)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&m_layoutD, m_problem.dType, m, n, m)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulDescCreate(&m_desc, HIPBLAS_COMPUTE_32F, HIP_R_32F)
                      != HIPBLAS_STATUS_SUCCESS)
            {
                ADD_FAILURE() << "hipblasLt layout or matmul descriptor creation failed";
                return false;
            }

            const int32_t opA = m_problem.transA;
            const int32_t opN = HIPBLAS_OP_N;
            hipblasLtMatmulDescSetAttribute(
                m_desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            hipblasLtMatmulDescSetAttribute(
                m_desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

            // The CU budget the StreamK grid selector reasons from. This is the
            // whole lever the clause-2 case below uses to reach its regime, and
            // it participates only in the problem hash and in grid selection,
            // never in a selection predicate.
            if(m_problem.smCountTarget > 0
               && hipblasLtMatmulDescSetAttribute(m_desc,
                                                  HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                                                  &m_problem.smCountTarget,
                                                  sizeof(m_problem.smCountTarget))
                      != HIPBLAS_STATUS_SUCCESS)
            {
                ADD_FAILURE() << "Setting SM_COUNT_TARGET must succeed";
                return false;
            }

            if(m_problem.streamKTileScheduling >= 0
               && hipblasLtMatmulDescSetAttribute(m_desc,
                                                  HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                                                  &m_problem.streamKTileScheduling,
                                                  sizeof(m_problem.streamKTileScheduling))
                      != HIPBLAS_STATUS_SUCCESS)
            {
                ADD_FAILURE() << "Setting STREAMK_TILE_SCHEDULING_EXT must succeed";
                return false;
            }

            if(m_problem.abType == HIP_R_8F_E4M3 && !m_problem.scaleAB
               && !setUpMxScales(skipReason))
                return false;

            if(m_problem.useBias)
            {
                // Constant bias across rows: identical A rows + identical bias
                // keeps the row-uniformity assertion meaningful.
                using namespace roc::hostnumerics;
                const auto recipe
                    = GenerationRecipe::realOnly(GenerationRecipe::constant({.value = 0.125}), 0);
                const auto bias      = generate(hostnumericsOperandType(m_problem.biasType),
                                           Shape{static_cast<size_t>(m)},
                                           recipe,
                                           roc::hostnumerics::Permutation::identity(1));
                const auto biasBytes = bias.rawEncodedBackingStorage();
                if(hipMemcpy(
                       m_deviceBias, biasBytes.data(), biasBytes.size(), hipMemcpyHostToDevice)
                   != hipSuccess)
                {
                    skipReason = "hipMemcpy of bias failed";
                    return false;
                }

                const hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_BIAS;
                const hipDataType         biasType = m_problem.biasType;
                if(hipblasLtMatmulDescSetAttribute(m_desc,
                                                   HIPBLASLT_MATMUL_DESC_EPILOGUE,
                                                   &epilogue,
                                                   sizeof(epilogue))
                       != HIPBLAS_STATUS_SUCCESS
                   || hipblasLtMatmulDescSetAttribute(m_desc,
                                                      HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                      &biasType,
                                                      sizeof(biasType))
                          != HIPBLAS_STATUS_SUCCESS
                   || hipblasLtMatmulDescSetAttribute(m_desc,
                                                      HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                      &m_deviceBias,
                                                      sizeof(m_deviceBias))
                          != HIPBLAS_STATUS_SUCCESS)
                {
                    ADD_FAILURE() << "Setting bias epilogue attributes must succeed";
                    return false;
                }
            }

            if(m_problem.scaleAB)
            {
                const float scales[2] = {1.5f, 0.625f};
                if(hipMalloc(&m_deviceScales, sizeof(scales)) != hipSuccess
                   || hipMemcpy(m_deviceScales, scales, sizeof(scales), hipMemcpyHostToDevice)
                          != hipSuccess)
                {
                    skipReason = "hipMalloc or hipMemcpy of the A and B scales failed";
                    return false;
                }
                float* scaleA = static_cast<float*>(m_deviceScales);
                float* scaleB = scaleA + 1;
                if(hipblasLtMatmulDescSetAttribute(
                       m_desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scaleA, sizeof(scaleA))
                       != HIPBLAS_STATUS_SUCCESS
                   || hipblasLtMatmulDescSetAttribute(
                          m_desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scaleB, sizeof(scaleB))
                          != HIPBLAS_STATUS_SUCCESS)
                {
                    ADD_FAILURE() << "Setting the A and B scale pointers must succeed";
                    return false;
                }
            }

            return true;
        }

        bool referenceOrderMatters() const
        {
            return hasOrderSensitiveColumn(m_problem, m_aVector, m_hostB);
        }

        std::vector<hipblasLtMatmulHeuristicResult_t> candidateAlgos(
            int& enumeratedCount, size_t sweepBudget = kMaxSweepCandidates)
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> supported;

            // The default heuristic picks go first: the regression shapes were
            // measured as non-uniform on exactly that path.
            appendSupported(heuristicPicks(4), 0, 1, kMaxHeuristicCandidates, supported);

            std::vector<hipblasLtMatmulHeuristicResult_t> enumerated;
            hipblaslt_ext::getAllAlgos(m_handle,
                                       hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                       m_problem.transA,
                                       HIPBLAS_OP_N,
                                       m_problem.abType,
                                       m_problem.abType,
                                       m_problem.dType,
                                       m_problem.dType,
                                       HIPBLAS_COMPUTE_32F,
                                       enumerated);
            enumeratedCount = static_cast<int>(enumerated.size());

            // getAllAlgos returns algorithms in solution-index order, where
            // neighbouring entries are near-identical kernels that behave the
            // same way, so the list is swept twice -- once from the front, once
            // with a coarse stride -- each with its own share of the budget:
            // whether a shape has a non-uniform algorithm at all turned out to
            // depend on which part of the list the candidates came from.
            const size_t stride = std::max<size_t>(1, enumerated.size() / 256);
            appendSupported(enumerated, 0, 1, sweepBudget, supported);
            appendSupported(enumerated, stride, stride, sweepBudget, supported);

            return supported;
        }

        // The heuristic's first pick with the mode either off or on, or false
        // when it has none.
        bool defaultPick(bool uniformMode, hipblasLtMatmulHeuristicResult_t& pick)
        {
            if(setUniformMode(uniformMode) != HIPBLAS_STATUS_SUCCESS)
                return false;
            const auto picks = heuristicPicks(1);
            if(picks.empty())
                return false;
            pick = picks.front();
            return true;
        }

        std::string solutionName(const hipblasLtMatmulHeuristicResult_t& candidate)
        {
            hipblasLtMatmulAlgo_t algo = candidate.algo;
            return hipblaslt_ext::getSolutionNameFromAlgo(m_handle, algo);
        }

        // The first runnable algorithm whose solution name starts with prefix,
        // whether or not the library logic picks it for this problem.
        bool namedAlgo(const std::string& prefix, hipblasLtMatmulHeuristicResult_t& found)
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> enumerated;
            hipblaslt_ext::getAllAlgos(m_handle,
                                       hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                       m_problem.transA,
                                       HIPBLAS_OP_N,
                                       m_problem.abType,
                                       m_problem.abType,
                                       m_problem.dType,
                                       m_problem.dType,
                                       HIPBLAS_COMPUTE_32F,
                                       enumerated);
            std::string unused;
            for(auto& candidate : enumerated)
            {
                if(solutionName(candidate).rfind(prefix, 0) == 0 && runnable(candidate, unused))
                {
                    found = candidate;
                    return true;
                }
            }
            return false;
        }

        // Runs the GEMM with the mode either off or on and, on success, leaves
        // the result in the host copy inspected by firstNonUniformRowOfLastRun.
        hipblasStatus_t run(const hipblasLtMatmulHeuristicResult_t& candidate, bool uniformMode)
        {
            const auto setStatus = setUniformMode(uniformMode);
            if(setStatus != HIPBLAS_STATUS_SUCCESS)
                return setStatus;

            static_cast<void>(hipMemsetAsync(m_deviceD, 0, m_hostD.size(), m_stream));

            const float           alpha = m_problem.alpha;
            const float           beta  = 0.0f;
            hipblasLtMatmulAlgo_t algo  = candidate.algo;

            const auto status = hipblasLtMatmul(m_handle,
                                                m_desc,
                                                &alpha,
                                                m_deviceA,
                                                m_layoutA,
                                                m_deviceB,
                                                m_layoutB,
                                                &beta,
                                                m_deviceD,
                                                m_layoutD,
                                                m_deviceD,
                                                m_layoutD,
                                                &algo,
                                                m_deviceWorkspace,
                                                candidate.workspaceSize,
                                                m_stream);
            if(status != HIPBLAS_STATUS_SUCCESS)
                return status;

            if(hipStreamSynchronize(m_stream) != hipSuccess)
                return HIPBLAS_STATUS_EXECUTION_FAILED;

            if(hipMemcpy(m_hostD.data(), m_deviceD, m_hostD.size(), hipMemcpyDeviceToHost)
               != hipSuccess)
                return HIPBLAS_STATUS_EXECUTION_FAILED;

            return HIPBLAS_STATUS_SUCCESS;
        }

        // D of the last run.
        const std::vector<uint8_t>& lastD() const
        {
            return m_hostD;
        }

        // Index of the first row of the last run that differs bitwise from row
        // 0, or -1 when every row is identical. A row of a column-major D is
        // strided, but "every row equals row 0" is the same statement as "every
        // column is constant", and a column is contiguous, so one memcmp of a
        // column against itself shifted by a single element settles the whole
        // column at memcmp speed.
        int64_t firstNonUniformRowOfLastRun() const
        {
            const int64_t m    = m_problem.m;
            const size_t  size = encodedElementBytes(m_problem.dType);
            for(int64_t col = 0; col < m_problem.n; ++col)
            {
                const uint8_t* base = m_hostD.data() + static_cast<size_t>(col * m) * size;
                if(std::memcmp(base, base + size, static_cast<size_t>(m - 1) * size) == 0)
                    continue;

                for(int64_t row = 1; row < m; ++row)
                    if(std::memcmp(base + static_cast<size_t>(row) * size, base, size) != 0)
                        return row;
            }
            return -1;
        }

        // The runnable algorithms of the whole enumeration that keep accepts,
        // at most budget of them, in solution-index order.
        std::vector<hipblasLtMatmulHeuristicResult_t> enumeratedAlgos(
            const std::function<bool(const hipblasLtMatmulHeuristicResult_t&)>& keep, size_t budget)
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> enumerated;
            hipblaslt_ext::getAllAlgos(m_handle,
                                       hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                       m_problem.transA,
                                       HIPBLAS_OP_N,
                                       m_problem.abType,
                                       m_problem.abType,
                                       m_problem.dType,
                                       m_problem.dType,
                                       HIPBLAS_COMPUTE_32F,
                                       enumerated);

            std::vector<hipblasLtMatmulHeuristicResult_t> kept;
            std::string                                   unused;
            for(auto& result : enumerated)
            {
                if(kept.size() >= budget)
                    break;
                if(keep(result) && runnable(result, unused))
                    kept.push_back(result);
            }
            return kept;
        }

    private:
        hipblasStatus_t setUniformMode(bool uniformMode)
        {
            const int32_t mode   = uniformMode ? 1 : 0;
            const auto    status = hipblasLtMatmulDescSetAttribute(
                m_desc, HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT, &mode, sizeof(mode));
            // Distinguished from a matmul-level refusal, which the caller is
            // allowed to accept: setting a legal mode value must always work.
            EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS)
                << "Setting UNIFORM_SUMMATION_ORDER_EXT to " << mode << " must succeed";
            return status;
        }

        // The heuristic's picks, best first, under whichever mode the
        // descriptor holds: candidateAlgos does not set one.
        std::vector<hipblasLtMatmulHeuristicResult_t> heuristicPicks(int requested)
        {
            hipblasLtMatmulPreference_t preference     = nullptr;
            uint64_t                    workspaceBytes = kWorkspaceBytes;
            hipblasLtMatmulPreferenceCreate(&preference);
            hipblasLtMatmulPreferenceSetAttribute(preference,
                                                  HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &workspaceBytes,
                                                  sizeof(workspaceBytes));

            std::vector<hipblasLtMatmulHeuristicResult_t> picks(requested);
            int                                           count = 0;
            hipblasLtMatmulAlgoGetHeuristic(m_handle,
                                            m_desc,
                                            m_layoutA,
                                            m_layoutB,
                                            m_layoutD,
                                            m_layoutD,
                                            preference,
                                            requested,
                                            picks.data(),
                                            &count);
            hipblasLtMatmulPreferenceDestroy(preference);
            picks.resize(static_cast<size_t>(std::max(count, 0)));
            return picks;
        }

        // Records the workspace this algorithm needs, or says why the library
        // cannot run it on this problem.
        bool runnable(hipblasLtMatmulHeuristicResult_t& candidate, std::string& reason)
        {
            const float alpha    = m_problem.alpha;
            const float beta     = 0.0f;
            size_t      required = 0;
            if(hipblaslt_ext::matmulIsAlgoSupported(m_handle,
                                                    m_desc,
                                                    &alpha,
                                                    m_layoutA,
                                                    m_layoutB,
                                                    &beta,
                                                    m_layoutD,
                                                    m_layoutD,
                                                    candidate.algo,
                                                    required)
               != HIPBLAS_STATUS_SUCCESS)
            {
                reason = "does not support this problem";
                return false;
            }
            if(required > kWorkspaceBytes)
            {
                reason = "needs " + std::to_string(required) + " workspace bytes, more than the "
                         + std::to_string(kWorkspaceBytes) + " this test allocates";
                return false;
            }

            candidate.workspaceSize = required;
            return true;
        }

        // Walks pool from first in steps of stride and moves at most budget
        // runnable entries into out.
        void appendSupported(const std::vector<hipblasLtMatmulHeuristicResult_t>& pool,
                             size_t                                               first,
                             size_t                                               stride,
                             size_t                                               budget,
                             std::vector<hipblasLtMatmulHeuristicResult_t>&       out)
        {
            std::string unused;
            size_t      taken = 0;
            for(size_t idx = first; idx < pool.size() && taken < budget; idx += stride)
            {
                hipblasLtMatmulHeuristicResult_t result = pool[idx];
                if(!runnable(result, unused))
                    continue;

                out.push_back(result);
                ++taken;
            }
        }

        // Constant scales keep every row of A identical and make the swizzle
        // layout irrelevant: each byte is 127, the E8M0 encoding of 1.0.
        bool setUpMxScales(std::string& skipReason)
        {
            const size_t scaleABytes = mxScaleBytes(m_problem.k, m_problem.m);
            const size_t scaleBBytes = mxScaleBytes(m_problem.k, m_problem.n);
            if(hipMalloc(&m_deviceScaleA, scaleABytes) != hipSuccess
               || hipMalloc(&m_deviceScaleB, scaleBBytes) != hipSuccess)
            {
                skipReason = "hipMalloc failed for the MX block scales";
                return false;
            }
            if(hipMemset(m_deviceScaleA, 127, scaleABytes) != hipSuccess
               || hipMemset(m_deviceScaleB, 127, scaleBBytes) != hipSuccess)
            {
                skipReason = "hipMemset of the MX block scales failed";
                return false;
            }

            const hipblasLtMatmulMatrixScale_t mode
                = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
            if(hipblasLtMatmulDescSetAttribute(
                   m_desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode))
                   != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulDescSetAttribute(
                      m_desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode))
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulDescSetAttribute(m_desc,
                                                  HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                  &m_deviceScaleA,
                                                  sizeof(m_deviceScaleA))
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulDescSetAttribute(m_desc,
                                                  HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                  &m_deviceScaleB,
                                                  sizeof(m_deviceScaleB))
                      != HIPBLAS_STATUS_SUCCESS)
            {
                ADD_FAILURE() << "Setting MX block scale attributes must succeed";
                return false;
            }
            return true;
        }

        bool uploadOperands(std::string& skipReason)
        {
            const int64_t m = m_problem.m;
            const int64_t n = m_problem.n;
            const int64_t k = m_problem.k;

            const uint64_t seed = 0x52755f31u ^ static_cast<uint32_t>(m * 31 + n * 17 + k);

            const bool e4m3 = m_problem.abType == HIP_R_8F_E4M3;
            if(m_problem.dType == HIP_R_32F && !e4m3)
            {
                m_aVector = generateWideRangeOperand(
                    m_problem.abType, static_cast<size_t>(k), seed + kOperandASeedOffset);
                m_hostB = generateWideRangeOperand(
                    m_problem.abType, static_cast<size_t>(k * n), seed + kOperandBSeedOffset);
            }
            else
            {
                // Sums of the wide-range fill differ between orders only in bits
                // a 16-bit D rounds away. Instead, each column pairs one large
                // product, at k = 0, with its exact negation at k / 2, among
                // small ones in [2^-4, 2^3): what the large product absorbs of the
                // small ones while it is pending depends on the order, by far more
                // than D's precision.
                // E4M3, whose maximum is 448, takes small values in [2^-6, 2^-3]
                // and the large values of generateLargeE4m3Operand.
                const int smallLower = e4m3 ? -6 : -4;
                const int smallUpper = e4m3 ? -4 : 2;
                m_aVector            = generateOperand(m_problem.abType,
                                            static_cast<size_t>(k),
                                            seed + kOperandASeedOffset,
                                            smallLower,
                                            smallUpper);
                m_hostB              = generateOperand(m_problem.abType,
                                          static_cast<size_t>(k * n),
                                          seed + kOperandBSeedOffset,
                                          smallLower,
                                          smallUpper);
                const auto large     = e4m3 ? generateLargeE4m3Operand(static_cast<size_t>(n + 1),
                                                                   seed + kOperandLargeSeedOffset)
                                            : generateOperand(m_problem.abType,
                                                          static_cast<size_t>(n + 1),
                                                          seed + kOperandLargeSeedOffset,
                                                          12,
                                                          12);
                const auto largeAt   = [&](int64_t index) {
                    return std::fabs(
                        large.loadAs<float>({static_cast<size_t>(index)}, truncateAndWrap));
                };
                m_aVector.storeFrom({0}, largeAt(n), truncateAndWrap);
                m_aVector.storeFrom({static_cast<size_t>(k / 2)}, largeAt(n), truncateAndWrap);
                for(int64_t col = 0; col < n; ++col)
                {
                    m_hostB.storeFrom(
                        {static_cast<size_t>(col * k)}, largeAt(col), truncateAndWrap);
                    m_hostB.storeFrom(
                        {static_cast<size_t>(col * k + k / 2)}, -largeAt(col), truncateAndWrap);
                }
            }

            const auto bStorage = m_hostB.rawEncodedBackingStorage();
            if(hipMemcpy(m_deviceB, bStorage.data(), bStorage.size(), hipMemcpyHostToDevice)
               != hipSuccess)
            {
                skipReason = "hipMemcpy of B failed";
                return false;
            }

            const size_t abBytes = encodedElementBytes(m_problem.abType);
            if(m_problem.transA == HIPBLAS_OP_T)
            {
                // Every column of a k x m A is the vector itself.
                const auto           aColumn = m_aVector.rawEncodedBackingStorage();
                std::vector<uint8_t> aBytes(aColumn.size() * static_cast<size_t>(m));
                for(int64_t col = 0; col < m; ++col)
                    std::memcpy(aBytes.data() + static_cast<size_t>(col) * aColumn.size(),
                                aColumn.data(),
                                aColumn.size());
                if(hipMemcpy(m_deviceA, aBytes.data(), aBytes.size(), hipMemcpyHostToDevice)
                   != hipSuccess)
                {
                    skipReason = "hipMemcpy of A failed";
                    return false;
                }
                return true;
            }

            // Column k of a column-major A is M copies of a[k], so A goes up one
            // column at a time and never needs an M*K host buffer.
            roc::hostnumerics::Tensor column(hostnumericsOperandType(m_problem.abType),
                                             roc::hostnumerics::Shape{static_cast<size_t>(m)});
            for(int64_t idx = 0; idx < k; ++idx)
            {
                const float value
                    = m_aVector.loadAs<float>({static_cast<size_t>(idx)}, truncateAndWrap);
                roc::hostnumerics::generate(
                    column, [value](std::span<const size_t>) { return value; }, truncateAndWrap);
                const auto columnStorage = column.rawEncodedBackingStorage();
                if(hipMemcpy(static_cast<uint8_t*>(m_deviceA)
                                 + static_cast<size_t>(idx * m) * abBytes,
                             columnStorage.data(),
                             columnStorage.size(),
                             hipMemcpyHostToDevice)
                   != hipSuccess)
                {
                    skipReason = "hipMemcpy of A failed";
                    return false;
                }
            }
            return true;
        }

        Problem                   m_problem;
        hipblasLtHandle_t         m_handle          = nullptr;
        hipStream_t               m_stream          = nullptr;
        hipblasLtMatrixLayout_t   m_layoutA         = nullptr;
        hipblasLtMatrixLayout_t   m_layoutB         = nullptr;
        hipblasLtMatrixLayout_t   m_layoutD         = nullptr;
        hipblasLtMatmulDesc_t     m_desc            = nullptr;
        void*                     m_deviceA         = nullptr;
        void*                     m_deviceB         = nullptr;
        void*                     m_deviceD         = nullptr;
        void*                     m_deviceBias      = nullptr;
        void*                     m_deviceScales    = nullptr;
        void*                     m_deviceScaleA    = nullptr;
        void*                     m_deviceScaleB    = nullptr;
        void*                     m_deviceWorkspace = nullptr;
        roc::hostnumerics::Tensor m_aVector{roc::hostnumerics::ScalarType::Float32,
                                            roc::hostnumerics::Shape{0}};
        roc::hostnumerics::Tensor m_hostB{roc::hostnumerics::ScalarType::Float32,
                                          roc::hostnumerics::Shape{0}};
        std::vector<uint8_t>      m_hostD;
    };

    TensileLite::ContractionProblemGemm tensileProblemFor(const Problem& problem,
                                                          size_t         workspaceBytes);

    // A fixture rather than bare TEST() only so the shared drivers can reach
    // RecordProperty, which gtest exposes to Test subclasses alone.
    class RowUniformity_pre_checkin : public ::testing::Test
    {
    protected:
        // Brings the harness up, or skips (no GPU, no memory) or fails (setUp
        // error, degenerate fill when requireOrderSensitiveFill). Callers must
        // stop on IsSkipped/HasFailure: a skip or an ADD_FAILURE inside a helper
        // does not return for them, and the harness is not usable afterwards.
        void prepare(RowUniformityHarness& harness, bool requireOrderSensitiveFill = true)
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";

            std::string skipReason;
            if(!harness.setUp(skipReason))
            {
                if(skipReason.empty())
                    return;
                GTEST_SKIP() << skipReason;
            }

            if(!requireOrderSensitiveFill)
                return;

            ASSERT_TRUE(harness.referenceOrderMatters())
                << "Every column has the same reference result in D across the tested summation "
                   "orders";
        }

        void checkRowUniformity(const Problem& problem)
        {
            RowUniformityHarness harness(problem);
            prepare(harness);
            if(IsSkipped() || HasFailure())
                return;

            int        enumeratedCount = 0;
            const auto candidates      = harness.candidateAlgos(enumeratedCount);

            int witnesses = 0;
            int honored   = 0;
            int rejected  = 0;

            for(const auto& candidate : candidates)
            {
                if(harness.run(candidate, /*uniformMode=*/false) != HIPBLAS_STATUS_SUCCESS)
                    continue;
                if(harness.firstNonUniformRowOfLastRun() < 0)
                    continue;

                ++witnesses;

                const auto status = harness.run(candidate, /*uniformMode=*/true);
                if(status == HIPBLAS_STATUS_INVALID_VALUE)
                {
                    // The mode may refuse a configuration it cannot make
                    // uniform, as long as it refuses cleanly.
                    ++rejected;
                    continue;
                }

                ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS)
                    << "Uniform summation order must either honor the request or reject it with "
                       "HIPBLAS_STATUS_INVALID_VALUE";

                const int64_t badRow = harness.firstNonUniformRowOfLastRun();
                // Name the solution: this assertion is the one CI reports, and
                // without the name its log says only that some algorithm in a
                // sweep of hundreds broke, which is not enough to reproduce.
                EXPECT_EQ(badRow, -1)
                    << "Row " << badRow << " of D differs bitwise from row 0 for "
                    << harness.solutionName(candidate)
                    << " with uniform summation order enabled";
                if(badRow < 0)
                    ++honored;
            }

            RecordProperty("algos_enumerated", enumeratedCount);
            RecordProperty("candidates_tried", static_cast<int>(candidates.size()));
            RecordProperty("witnesses", witnesses);
            RecordProperty("honored", honored);
            RecordProperty("rejected", rejected);

            if(witnesses == 0)
                GTEST_SKIP() << "No algorithm produced non-uniform rows with the mode off, so "
                                "this run cannot witness the guarantee. arch="
                             << gpuArchName() << " problem=" << problem.m << "x" << problem.n << "x"
                             << problem.k << " algos_enumerated=" << enumeratedCount
                             << " candidates_tried=" << candidates.size();
        }

        // checkRowUniformity accepts a clean refusal for every candidate, so it
        // can report green having exercised only the launch gate's rejection
        // path and never the repair the mode exists to perform. This driver
        // selects candidates by the same metadata the gate reasons from -- any
        // kernel that declares a stagger, whose StaggerU the host-side clamp
        // therefore has to settle -- and then asserts the outcome. Selecting on
        // metadata rather than on the observed result is what stops the
        // assertion being circular, and it replaces an earlier pair of pinned
        // solution indices that could not survive either a retune or a change
        // of architecture.
        void checkClampRepairedSolutions(const Problem& problem)
        {
            RowUniformityHarness harness(problem);
            prepare(harness);
            if(IsSkipped() || HasFailure())
                return;

            std::string libraryReason;
            if(!masterLibrary(libraryReason))
                GTEST_SKIP() << libraryReason;

            int        enumeratedCount = 0;
            const auto candidates      = harness.candidateAlgos(enumeratedCount);

            int         staggering  = 0;
            int         reachable   = 0;
            int         unreachable = 0;
            int         honored     = 0;
            int         repaired    = 0;
            int         unresolved  = 0;
            std::string lastUnresolved;

            for(const auto& candidate : candidates)
            {
                SolutionStagger stagger;
                std::string     reason;
                if(!staggerMetadata(candidate, stagger, reason))
                {
                    // Not a failure on its own: the runtime may have resolved a
                    // different library than the probe above found, and an index
                    // it never loaded says nothing about the mode. The tally is
                    // what distinguishes that from an odd solution or two.
                    ++unresolved;
                    lastUnresolved = reason;
                    continue;
                }

                if(stagger.staggerU == 0)
                    continue;

                ++staggering;
                const std::string name = harness.solutionName(candidate);

                // SupportCustomStaggerU: False does not mean the kernel found
                // its stagger somewhere the clamp cannot reach. It means only
                // that the host leaves the packed StaggerU field at 0, and a
                // generated kernel reads StaggerU from that field and nowhere
                // else. So these are admitted like any other staggering
                // solution and held to the same bitwise row-uniformity
                // assertion below, which is what would catch a stagger the
                // clamp really had failed to reach. Only frozen hand-written
                // custom kernels can carry one, and the gate refuses those.
                if(stagger.clampCanReach)
                    ++reachable;
                else
                    ++unreachable;

                if(harness.run(candidate, /*uniformMode=*/false) != HIPBLAS_STATUS_SUCCESS)
                    continue;

                // Staggering metadata does not guarantee this shape actually
                // reduces in a differing order, and a solution already uniform
                // with the mode off would satisfy the assertion below without
                // the clamp having repaired anything.
                const bool brokenAtBaseline = harness.firstNonUniformRowOfLastRun() >= 0;

                const auto status = harness.run(candidate, /*uniformMode=*/true);
                // Reaching the clamp settles StaggerU, but the gate refuses on
                // other grounds too -- an uneven Stream-K partition, atomic
                // accumulation -- so a clean refusal stays admissible here.
                if(status == HIPBLAS_STATUS_INVALID_VALUE)
                    continue;

                ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS)
                    << "Uniform summation order must either honor " << name
                    << " or reject it with HIPBLAS_STATUS_INVALID_VALUE";

                ++honored;
                if(brokenAtBaseline)
                    ++repaired;

                const int64_t badRow = harness.firstNonUniformRowOfLastRun();
                EXPECT_EQ(badRow, -1)
                    << "Row " << badRow << " of D differs bitwise from row 0 for " << name
                    << ", a staggering solution, with uniform summation order enabled";
            }

            RecordProperty("algos_enumerated", enumeratedCount);
            RecordProperty("candidates_tried", static_cast<int>(candidates.size()));
            RecordProperty("staggering", staggering);
            RecordProperty("clamp_reachable", reachable);
            RecordProperty("clamp_unreachable", unreachable);
            RecordProperty("honored", honored);
            RecordProperty("repaired", repaired);
            RecordProperty("unresolved", unresolved);

            // Every candidate unresolved means the library loaded here is not
            // the one the runtime enumerated from, so no conclusion below is
            // about the shipped solutions.
            ASSERT_LT(static_cast<size_t>(unresolved), candidates.size())
                << "No enumerated solution was found in the library this test loaded, so the "
                   "probe resolved a different library than the runtime uses. Last reason: "
                << lastUnresolved;

            // Skipping rather than passing is the point: with no solution that
            // was non-uniform without the mode and honored with it, nothing
            // above witnessed a repair, and this case must not be mistaken for
            // coverage of one.
            if(repaired == 0)
                GTEST_SKIP() << "No staggering solution was both non-uniform with the mode off "
                                "and honored with it on, so this run cannot "
                                "witness a repair. arch="
                             << gpuArchName() << " problem=" << problem.m << "x" << problem.n << "x"
                             << problem.k << " algos_enumerated=" << enumeratedCount
                             << " candidates_tried=" << candidates.size()
                             << " staggering=" << staggering << " clamp_reachable=" << reachable
                             << " clamp_unreachable=" << unreachable << " honored=" << honored;
        }

        // Unlike checkRowUniformity, needs no witness with the mode off: the
        // default heuristic picks run once with the mode on and must either be
        // row-uniform or refused cleanly. When the default pick with the mode
        // off is a kernel whose custom.config declares uniformSummationOrder,
        // the mode must keep it as the pick: when uniform summation order
        // refused such kernels (#14010), nothing failed, they just stopped
        // being picked. The check keys on the declaration rather than on a
        // device, CU count or kernel name, so it follows the logic files
        // instead of copying them, and rather than on
        // uniformSummationOrderSupported(), which is the filter under test. A
        // problem the mode leaves without a pick fails; one with no pick either
        // way is skipped.
        void checkDefaultPicksUniform(const Problem& problem)
        {
            RowUniformityHarness harness(problem);
            prepare(harness);
            if(IsSkipped() || HasFailure())
                return;

            int enumeratedCount = 0;
            // Asked before defaultPick sets the mode, so these are the picks under
            // the handle's default: uniform summation order on.
            const auto candidates = harness.candidateAlgos(enumeratedCount, /*sweepBudget=*/0);

            hipblasLtMatmulHeuristicResult_t pickOff{};
            const bool        hasPickOff = harness.defaultPick(/*uniformMode=*/false, pickOff);
            const std::string nameOff = hasPickOff ? harness.solutionName(pickOff) : std::string();
            if(hasPickOff)
            {
                std::string       unresolved;
                const auto        solution = solutionForAlgo(pickOff, unresolved);
                ASSERT_TRUE(solution) << "Cannot tell whether " << nameOff
                                      << " declares uniformSummationOrder: " << unresolved;
                const bool declared = solution->customKernel.uniformSummationOrder;
                RecordProperty("default_pick_mode_off", nameOff);
                RecordProperty("declares_uniform_order", declared ? 1 : 0);

                if(declared)
                {
                    hipblasLtMatmulHeuristicResult_t pickOn{};
                    const std::string nameOn = harness.defaultPick(/*uniformMode=*/true, pickOn)
                                                   ? harness.solutionName(pickOn)
                                                   : std::string("<none>");
                    RecordProperty("default_pick_mode_on", nameOn);
                    if(nameOn != nameOff)
                    {
                        const bool runs
                            = harness.run(pickOff, /*uniformMode=*/true) == HIPBLAS_STATUS_SUCCESS;
                        ADD_FAILURE()
                            << nameOff << " declares uniformSummationOrder and is the default "
                            << "pick with the mode off, but with the mode on the default pick is "
                            << nameOn << ". "
                            << (runs ? "The library still runs it with the mode on, so the mode "
                                       "cost it its rank."
                                     : "The library refuses to run it with the mode on.");
                    }
                }
            }

            if(candidates.empty())
            {
                ASSERT_FALSE(hasPickOff)
                    << "With the mode off the default pick is " << nameOff
                    << ", but with the mode on the heuristic offers nothing this test can run";
                GTEST_SKIP() << "No heuristic pick for this problem on " << gpuArchName()
                             << ", with the mode on or off";
            }

            for(const auto& candidate : candidates)
            {
                const auto status = harness.run(candidate, /*uniformMode=*/true);
                if(status == HIPBLAS_STATUS_INVALID_VALUE)
                    continue;
                ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS);
                const int64_t badRow = harness.firstNonUniformRowOfLastRun();
                EXPECT_EQ(badRow, -1)
                    << "Row " << badRow << " of D differs bitwise from row 0 for "
                    << harness.solutionName(candidate) << " with uniform summation order enabled"
                    << " and smCountTarget=" << problem.smCountTarget;
            }
        }

        // For a case written to test one kernel: on a 256-CU gfx950, the part the
        // skinny logic rows were measured on, the default pick with the mode on
        // must be that kernel, so a logic change that routes the shape elsewhere
        // fails instead of leaving the kernel untested. Other devices and CU
        // counts are not checked.
        void expectGfx950Pick(const Problem& problem, const char* kernelPrefix)
        {
            if(gpuArchName().rfind("gfx950", 0) != 0)
                return;
            ASSERT_NE(currentCUCount(), 0)
                << "TensileLite cannot describe this gfx950, so the test cannot tell whether "
                   "the skinny-kernel logic applies";
            if(currentCUCount() != 256)
                return;

            RowUniformityHarness harness(problem);
            prepare(harness, /*requireOrderSensitiveFill=*/false);
            if(IsSkipped() || HasFailure())
                return;

            hipblasLtMatmulHeuristicResult_t pick{};
            ASSERT_TRUE(harness.defaultPick(/*uniformMode=*/true, pick))
                << "No heuristic pick for this problem";
            const std::string name = harness.solutionName(pick);
            RecordProperty("gfx950_pick", name);
            ASSERT_EQ(name.rfind(kernelPrefix, 0), 0u)
                << "The default pick is " << name << ", not " << kernelPrefix
                << ", so this case no longer tests that kernel";
        }

        // Runs the gfx950 kernel whose name starts with gfx950Kernel with the mode
        // on, for a problem the library logic leaves to another kernel, and checks
        // that its rows are uniform. Skipped where the kernel does not exist.
        void checkNamedAlgoUniform(const Problem& problem, const char* gfx950Kernel)
        {
            if(gpuArchName().rfind("gfx950", 0) != 0)
                GTEST_SKIP() << gfx950Kernel << " is a gfx950 kernel";
            RowUniformityHarness harness(problem);
            prepare(harness);
            if(IsSkipped() || HasFailure())
                return;

            hipblasLtMatmulHeuristicResult_t candidate{};
            ASSERT_TRUE(harness.namedAlgo(gfx950Kernel, candidate))
                << "No runnable " << gfx950Kernel << " algorithm for this problem";
            ASSERT_EQ(harness.run(candidate, /*uniformMode=*/true), HIPBLAS_STATUS_SUCCESS);
            const int64_t badRow = harness.firstNonUniformRowOfLastRun();
            EXPECT_EQ(badRow, -1) << "Row " << badRow << " of D differs bitwise from row 0 for "
                                  << harness.solutionName(candidate)
                                  << " with uniform summation order enabled";
        }

        // Runs the gfx950 kernel whose name starts with gfx950Kernel three times on
        // one handle. wvSplitKrc keeps arrival counters in its stream's block of the
        // Stream-K flag table, and the last K block to arrive clears them. A counter
        // left set would make the next call sum a row block early or never; run()
        // zeroes D first, so either shows.
        void checkNamedAlgoRepeats(const Problem& problem, const char* gfx950Kernel)
        {
            if(gpuArchName().rfind("gfx950", 0) != 0)
                GTEST_SKIP() << gfx950Kernel << " is a gfx950 kernel";
            RowUniformityHarness harness(problem);
            prepare(harness, /*requireOrderSensitiveFill=*/false);
            if(IsSkipped() || HasFailure())
                return;

            hipblasLtMatmulHeuristicResult_t candidate{};
            ASSERT_TRUE(harness.namedAlgo(gfx950Kernel, candidate))
                << "No runnable " << gfx950Kernel << " algorithm for this problem";
            ASSERT_EQ(harness.run(candidate, /*uniformMode=*/true), HIPBLAS_STATUS_SUCCESS);
            const std::vector<uint8_t> first = harness.lastD();
            ASSERT_TRUE(std::any_of(first.begin(), first.end(), [](uint8_t b) { return b != 0; }))
                << "D is zero after the first call of " << harness.solutionName(candidate);
            for(int call = 2; call <= 3; ++call)
            {
                ASSERT_EQ(harness.run(candidate, /*uniformMode=*/true), HIPBLAS_STATUS_SUCCESS);
                EXPECT_TRUE(harness.lastD() == first)
                    << "Call " << call << " of " << harness.solutionName(candidate)
                    << " on the same handle does not reproduce D";
            }
        }

        // Whether the launch of candidate split its tiles and reduced them as
        // asked; adds a failure saying how it did not.
        bool launchSplit(const hipblasLtMatmulHeuristicResult_t&    candidate,
                         const std::string&                         name,
                         const TensileLite::ContractionProblemGemm& tensile,
                         const TensileLite::Hardware&               hardware,
                         size_t                                     queriedWorkspace,
                         const Problem&                             problem,
                         bool                                       parallel)
        {
            std::string   reason;
            LaunchedSplit launched;
            auto          solution = solutionForAlgo(candidate, reason);
            if(!solution || !launchedDynamicSplit(*solution, tensile, hardware, launched, reason))
            {
                ADD_FAILURE() << name << ": " << reason;
                return false;
            }
            const size_t parts = size_t{launched.tiles} * launched.split;
            if(launched.tiles == 0 || launched.split < 2 || launched.parallel != parallel)
            {
                ADD_FAILURE() << name << " launched " << launched.tiles << " tiles in "
                              << launched.split << " parts reduced "
                              << (launched.parallel ? "in parallel" : "by the arrival fixup")
                              << ", not the split predicted for it";
                return false;
            }
            if(queriedWorkspace != solution->partialTileSize(parts))
            {
                ADD_FAILURE() << "hipBLASLt asked " << queriedWorkspace << " workspace bytes for "
                              << name << ", not the " << solution->partialTileSize(parts) << " its "
                              << parts << " launched parts need";
                return false;
            }
            if(problem.smCountTarget > 0 && parts > static_cast<size_t>(problem.smCountTarget))
            {
                ADD_FAILURE() << name << " launched " << launched.tiles << " tiles in "
                              << launched.split << " parts under a " << problem.smCountTarget
                              << "-CU hint";
                return false;
            }
            return true;
        }

        // Runs, with the mode on, the enumerated solutions whose dynamic StreamK
        // decomposition (StreamK::Dynamic::computeSplit, as the library resolves
        // it for this problem) splits tiles and reduces them in parallel or by
        // the arrival fixup, as asked, and requires D row-uniform. Each runs
        // with the whole workspace, so the launch resolves the split predicted
        // here; a run counts as honored only once its kernel arguments carry a
        // split with that reduction, the workspace hipBLASLt asked for holds
        // exactly its parts, and, under a CU-count hint (smCountTarget), the
        // parts fit the hint. A clean refusal is allowed, but on a 256-CU
        // gfx950 at least one split solution must be honored; elsewhere none
        // is a skip.
        void checkDynamicSplitUniform(const Problem& problem, bool parallel)
        {
            RowUniformityHarness harness(problem);
            // These cases check that a split launch is honored and its rows stay
            // uniform. The CPU forward/reverse probe does not reflect the GPU's
            // summation order and depends on the standard library's distributions.
            prepare(harness, /*requireOrderSensitiveFill=*/false);
            if(IsSkipped() || HasFailure())
                return;

            std::string libraryReason;
            if(!masterLibrary(libraryReason))
                GTEST_SKIP() << libraryReason;
            auto hardware = currentHardware();
            if(!hardware)
                GTEST_SKIP() << "could not describe the current device to TensileLite";

            auto tensile = tensileProblemFor(problem, kWorkspaceBytes);
            if(problem.streamKTileScheduling >= 0)
                tensile.setParams().setStreamKTileSchedulingMode(problem.streamKTileScheduling);

            auto splitsTiles = [&](const hipblasLtMatmulHeuristicResult_t& candidate) {
                std::string unused;
                auto        solution = solutionForAlgo(candidate, unused);
                if(!solution || !solution->sizeMapping.isStreamK())
                    return false;
                const auto& sizeMapping = solution->sizeMapping;
                const bool  dynamicQueue
                    = sizeMapping.hasDynamicAssignment()
                      || (sizeMapping.hasHybridAssignment()
                          && solution->streamK5EffectiveDynamic(tensile, *hardware));
                if(!dynamicQueue)
                    return false;
                const size_t tiles = tensile.getNumTiles(sizeMapping, 1);
                const auto   split = solution->streamKDynamicDecomposition(tensile, *hardware, tiles);
                return split.tiles > 0 && split.parallel == parallel;
            };
            const auto candidates
                = harness.enumeratedAlgos(splitsTiles, kMaxDynamicSplitCandidates);

            int honored = 0;
            for(auto candidate : candidates)
            {
                // What hipBLASLt's own workspace query asked for this algorithm.
                const size_t queriedWorkspace = candidate.workspaceSize;
                candidate.workspaceSize       = kWorkspaceBytes;
                const std::string name        = harness.solutionName(candidate);
                const auto        status      = harness.run(candidate, /*uniformMode=*/true);
                if(status == HIPBLAS_STATUS_INVALID_VALUE)
                    continue;
                ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS)
                    << "Uniform summation order must either honor " << name
                    << " or reject it with HIPBLAS_STATUS_INVALID_VALUE";

                const int64_t bad = harness.firstNonUniformRowOfLastRun();
                EXPECT_EQ(bad, -1)
                    << "Row " << bad << " of D differs bitwise from row 0 for " << name
                    << ", a split dynamic StreamK launch, with uniform "
                       "summation order enabled";
                if(bad < 0
                   && launchSplit(
                       candidate, name, tensile, *hardware, queriedWorkspace, problem, parallel))
                    ++honored;
            }

            RecordProperty("split_candidates", static_cast<int>(candidates.size()));
            RecordProperty("honored", honored);

            if(honored == 0)
            {
                const bool gfx950 = gpuArchName().rfind("gfx950", 0) == 0;
                if(gfx950 && currentCUCount() == 256)
                    ADD_FAILURE() << "No split dynamic StreamK solution reduced "
                                  << (parallel ? "in parallel" : "by the arrival fixup")
                                  << " was honored for " << problem.m << "x" << problem.n << "x"
                                  << problem.k
                                  << " (split_candidates=" << candidates.size()
                                  << "), so this case no longer covers the split";
                else
                    GTEST_SKIP() << "No split dynamic StreamK solution was honored on "
                                 << gpuArchName();
            }
        }

        // For the gfx12 skinny kernels, whose logic (asm_full/<arch>/Range/) is for
        // devices of that architecture that report logicCUCount CUs: 16 on gfx1200,
        // the RX 9060 XT, and 32 on gfx1201, the RX 9070 XT. There the default pick
        // with the mode on must be the named kernel, and the default picks must
        // keep rows uniform. Other devices and CU counts skip: the shapes reach
        // other kernels there.
        void checkGfx12PickUniform(const Problem& problem,
                                   const char*    kernelPrefix,
                                   const char*    arch,
                                   int            logicCUCount)
        {
            if(gpuArchName().rfind(arch, 0) != 0)
                GTEST_SKIP() << kernelPrefix << " is a " << arch << " kernel";
            const int computeUnits = currentCUCount();
            ASSERT_NE(computeUnits, 0)
                << "TensileLite cannot describe this " << arch
                << ", so the test cannot tell whether the skinny-kernel logic applies";
            if(computeUnits != logicCUCount)
                GTEST_SKIP() << "The " << arch << " skinny-kernel logic is for " << logicCUCount
                             << " CUs; this " << arch << " has " << computeUnits;

            {
                RowUniformityHarness harness(problem);
                prepare(harness, /*requireOrderSensitiveFill=*/false);
                if(IsSkipped() || HasFailure())
                    return;

                hipblasLtMatmulHeuristicResult_t pick{};
                ASSERT_TRUE(harness.defaultPick(/*uniformMode=*/true, pick))
                    << "No heuristic pick for this problem";
                const std::string name = harness.solutionName(pick);
                RecordProperty(std::string(arch) + "_pick", name);
                ASSERT_EQ(name.rfind(kernelPrefix, 0), 0u)
                    << "The default pick is " << name << ", not " << kernelPrefix
                    << ", so this case no longer tests that kernel";
            }
            checkDefaultPicksUniform(problem);
        }
    };

    // A CU budget makes the heuristic pick the dynamic work-queue sub-mode of
    // Hybrid StreamK (perTileExtraIters); with tiles > grid one workgroup runs
    // several whole tiles, and every one of them must reduce in the same
    // order. Uniform summation order turns StaggerU off; a stagger that reached
    // only the later tiles a workgroup picks up would still show up here, as
    // rows of one tile reducing differently from rows of another.
    // gfx950: MT96x32x128 Hybrid, 768 tiles on a 512-workgroup grid.
    TEST_F(RowUniformity_pre_checkin, HybridDynamicMultiTile_1536x1536x2048_SmCount160)
    {
        checkDefaultPicksUniform({1536, 1536, 2048, HIP_R_32F, 160});
    }

    // The gfx1201 skinny TN custom kernels (vLLM wvSplitK and wvSplitKQ)
    // declare uniformSummationOrder in their custom.config too, and the gfx1201
    // logic files route these shapes to them; each case names its kernel. A bias
    // of D's type with alpha 0.7: alpha * dot rounds before the bias is added.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1201Bf16_4096x1x4096)
    {
        checkGfx12PickUniform({4096, 1, 4096, HIP_R_16BF, 0, false, HIPBLAS_OP_T, HIP_R_16BF},
                              "wvSplitK_vllm_bf16_tn_n1_y1u4_gfx1201",
                              "gfx1201",
                              32);
    }

    // m % 4 != 0: the last YTILE = 4 row tile is partial.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1201F16BiasTail_4097x3x10248)
    {
        Problem problem{4097, 3, 10248, HIP_R_16F, 0, true, HIPBLAS_OP_T, HIP_R_16F};
        problem.biasType = HIP_R_16F;
        problem.alpha    = 0.7f;
        checkGfx12PickUniform(problem, "wvSplitK_vllm_f16_tn_n3_y4u2_gfx1201", "gfx1201", 32);
    }

    // m odd: the last YTILE = 2 row tile is partial.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1201Bf16BiasTail_3075x5x4096)
    {
        Problem problem{3075, 5, 4096, HIP_R_16BF, 0, true, HIPBLAS_OP_T, HIP_R_16BF};
        problem.biasType = HIP_R_16BF;
        problem.alpha    = 0.7f;
        checkGfx12PickUniform(problem, "wvSplitK_vllm_bf16_tn_n5_y2u4_gfx1201", "gfx1201", 32);
    }

    // n * K past the 32K-element LDS stage: K is staged in chunks; m odd, so
    // the last YTILE = 2 row tile is partial too.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1201Bf16BiasLdsChunked_2049x4x10248)
    {
        Problem problem{2049, 4, 10248, HIP_R_16BF, 0, true, HIPBLAS_OP_T, HIP_R_16BF};
        problem.biasType = HIP_R_16BF;
        problem.alpha    = 0.7f;
        checkGfx12PickUniform(problem, "wvSplitK_vllm_bf16_tn_n4_y2u2_gfx1201", "gfx1201", 32);
    }

    // FP8 A and B with scalar scales: the wvSplitKQ kernels, here with FP16 D.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1201F8F16_1031x2x20480)
    {
        Problem problem{1031, 2, 20480, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16F};
        problem.scaleAB = true;
        checkGfx12PickUniform(problem, "wvSplitKQ_vllm_f8_f16_tn_n2_y1u4_gfx1201", "gfx1201", 32);
    }

    // m odd: the last YTILE = 2 row tile is partial.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1201F8F16Tail_1031x3x20496)
    {
        Problem problem{1031, 3, 20496, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16F};
        problem.scaleAB = true;
        checkGfx12PickUniform(problem, "wvSplitKQ_vllm_f8_f16_tn_n3_y2u4_gfx1201", "gfx1201", 32);
    }

    // n * K is past the 64 KB LDS stage, so the last tokens' tails come from
    // global memory.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1201F8F16Bias_1031x4x20480)
    {
        Problem problem{1031, 4, 20480, HIP_R_8F_E4M3, 0, true, HIPBLAS_OP_T, HIP_R_16F};
        problem.biasType = HIP_R_16F;
        problem.alpha    = 0.7f;
        problem.scaleAB  = true;
        checkGfx12PickUniform(problem, "wvSplitKQ_vllm_f8_f16_tn_n4_y1u4_gfx1201", "gfx1201", 32);
    }

    // The same kernels built for gfx1200, which its logic files route these shapes
    // to on devices that report 16 CUs; each case names its kernel.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1200Bf16_4096x1x4096)
    {
        checkGfx12PickUniform({4096, 1, 4096, HIP_R_16BF, 0, false, HIPBLAS_OP_T, HIP_R_16BF},
                              "wvSplitK_vllm_bf16_tn_n1_y1u4_gfx1200",
                              "gfx1200",
                              16);
    }

    // m % 4 != 0: the last YTILE = 4 row tile is partial.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1200F16BiasTail_4097x3x10248)
    {
        Problem problem{4097, 3, 10248, HIP_R_16F, 0, true, HIPBLAS_OP_T, HIP_R_16F};
        problem.biasType = HIP_R_16F;
        problem.alpha    = 0.7f;
        checkGfx12PickUniform(problem, "wvSplitK_vllm_f16_tn_n3_y4u2_gfx1200", "gfx1200", 16);
    }

    // m odd: the last YTILE = 2 row tile is partial.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1200Bf16BiasTail_3071x5x5128)
    {
        Problem problem{3071, 5, 5128, HIP_R_16BF, 0, true, HIPBLAS_OP_T, HIP_R_16BF};
        problem.biasType = HIP_R_16BF;
        problem.alpha    = 0.7f;
        checkGfx12PickUniform(problem, "wvSplitK_vllm_bf16_tn_n5_y2u4_gfx1200", "gfx1200", 16);
    }

    // n * K past the 32K-element LDS stage: K is staged in chunks; m odd, so
    // the last YTILE = 2 row tile is partial too.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1200Bf16BiasLdsChunked_1535x4x10248)
    {
        Problem problem{1535, 4, 10248, HIP_R_16BF, 0, true, HIPBLAS_OP_T, HIP_R_16BF};
        problem.biasType = HIP_R_16BF;
        problem.alpha    = 0.7f;
        checkGfx12PickUniform(problem, "wvSplitK_vllm_bf16_tn_n4_y2u2_gfx1200", "gfx1200", 16);
    }

    // FP8 A and B with scalar scales: the wvSplitKQ kernels, here with FP16 D.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1200F8F16_1031x2x20480)
    {
        Problem problem{1031, 2, 20480, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16F};
        problem.scaleAB = true;
        checkGfx12PickUniform(problem, "wvSplitKQ_vllm_f8_f16_tn_n2_y1u4_gfx1200", "gfx1200", 16);
    }

    // m odd: the last YTILE = 2 row tile is partial.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1200F8F16Tail_1031x3x20496)
    {
        Problem problem{1031, 3, 20496, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16F};
        problem.scaleAB = true;
        checkGfx12PickUniform(problem, "wvSplitKQ_vllm_f8_f16_tn_n3_y2u4_gfx1200", "gfx1200", 16);
    }

    // n * K is past the 64 KB LDS stage, so the last tokens' tails come from
    // global memory; m odd, so the last YTILE = 2 row tile is partial.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnGfx1200F8F16Bias_1031x4x20480)
    {
        Problem problem{1031, 4, 20480, HIP_R_8F_E4M3, 0, true, HIPBLAS_OP_T, HIP_R_16F};
        problem.biasType = HIP_R_16F;
        problem.alpha    = 0.7f;
        problem.scaleAB  = true;
        checkGfx12PickUniform(problem, "wvSplitKQ_vllm_f8_f16_tn_n4_y2u4_gfx1200", "gfx1200", 16);
    }

    // Few tiles and a long K with Hybrid's dynamic mode requested: the host
    // cuts every tile into the same parts and the last part to arrive folds
    // them in part order. gfx950: MT128x128 kernels give 81 tiles in 3 parts.
    TEST_F(RowUniformity_pre_checkin, HybridDynamicSplit_1152x1152x16384)
    {
        checkDynamicSplitUniform(
            {1152, 1152, 16384, HIP_R_32F, 0, false, HIPBLAS_OP_N, HIP_R_32F, 1}, false);
    }

    // At most a quarter as many tiles as CUs: the parts are summed in part
    // order by the parallel (PostGSU) reduction. gfx950: MT128x128 kernels give
    // 16 tiles in 16 parts.
    TEST_F(RowUniformity_pre_checkin, HybridDynamicParallel_512x512x32768)
    {
        checkDynamicSplitUniform(
            {512, 512, 32768, HIP_R_32F, 0, false, HIPBLAS_OP_N, HIP_R_32F, 1}, true);
    }

    // A 128-CU hint: the split follows static StreamK's grid for 128 CUs, so
    // the launched parts fit the hint. gfx950: MT128x128 kernels give 42 tiles.
    TEST_F(RowUniformity_pre_checkin, HybridDynamicSplit_896x768x16384_SmCount128)
    {
        checkDynamicSplitUniform(
            {896, 768, 16384, HIP_R_32F, 128, false, HIPBLAS_OP_N, HIP_R_32F, 1}, false);
    }

    // Shapes the logic files route to the gfx950 skinny TN custom kernels, which
    // declare uniformSummationOrder in their custom.config; where one of them is
    // the default pick, checkDefaultPicksUniform requires the mode to keep it.
    // A is TN and D takes A's type, as the kernels require.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnBf16_4096x1x4096)
    {
        checkDefaultPicksUniform({4096, 1, 4096, HIP_R_16BF, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    // m % 3 != 0: the last YTILE = 3 row tile shifts down over rows the
    // previous one wrote.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnF16Tail_8191x5x1024)
    {
        checkDefaultPicksUniform({8191, 5, 1024, HIP_R_16F, 0, false, HIPBLAS_OP_T, HIP_R_16F});
    }

    // n * K past the 80K-element LDS stage: K is staged in chunks.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnBf16LdsChunked_1024x3x28672)
    {
        checkDefaultPicksUniform({1024, 3, 28672, HIP_R_16BF, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    // The rocBLAS kernel that reads n from its arguments.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnBf16Rocblas_4096x3x256)
    {
        checkDefaultPicksUniform({4096, 3, 256, HIP_R_16BF, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    // The bias epilogue, with alpha 0.7 so alpha * dot rounds before the bias
    // is added, and m % 3 != 0 so the last YTILE = 3 row tile is partial.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnBf16BiasTail_12290x4x10248)
    {
        Problem problem{12290, 4, 10248, HIP_R_16BF, 0, true, HIPBLAS_OP_T, HIP_R_16BF};
        problem.biasType = HIP_R_16BF;
        problem.alpha    = 0.7f;
        ASSERT_NO_FATAL_FAILURE(expectGfx950Pick(problem, "wvSplitK_vllm_bf16_tn_n4_y3u2"));
        checkDefaultPicksUniform(problem);
    }

    // The same past the LDS stage, where K is staged in chunks.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnF16BiasTailLdsChunked_4097x5x16400)
    {
        Problem problem{4097, 5, 16400, HIP_R_16F, 0, true, HIPBLAS_OP_T, HIP_R_16F};
        problem.biasType = HIP_R_16F;
        problem.alpha    = 0.7f;
        ASSERT_NO_FATAL_FAILURE(expectGfx950Pick(problem, "wvSplitK_vllm_f16_tn_n5_y3u2"));
        checkDefaultPicksUniform(problem);
    }

    // FP8 A and B with scalar scales: the wvSplitKQ kernels.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnF8Bf16_4096x1x4096)
    {
        Problem problem{4096, 1, 4096, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF};
        problem.scaleAB = true;
        ASSERT_NO_FATAL_FAILURE(expectGfx950Pick(problem, "wvSplitKQ_vllm_f8_bf16_tn_n1_"));
        checkDefaultPicksUniform(problem);
    }

    // m odd: the last YTILE = 2 row tile is partial. n * K is past the 160 KB
    // LDS stage, so the last token's tail comes from global memory. A bias of
    // D's type with alpha 0.7: alpha * dot rounds before the bias is added.
    // The library logic leaves this shape to Tensile, so the test names the kernel.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnF8F16BiasTail_1031x4x41984)
    {
        Problem problem{1031, 4, 41984, HIP_R_8F_E4M3, 0, true, HIPBLAS_OP_T, HIP_R_16F};
        problem.biasType = HIP_R_16F;
        problem.alpha    = 0.7f;
        problem.scaleAB  = true;
        checkNamedAlgoUniform(problem, "wvSplitKQ_vllm_f8_f16_tn_n4_");
    }

    // vLLM's wvSplitKrc: K split over workgroups, the last of a row block to
    // arrive summing the partials in K-block order. A bias of D's type with alpha
    // 0.7, and m not a multiple of the 32-row block.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnKrcBf16BiasTail_272x32x7168)
    {
        Problem problem{272, 32, 7168, HIP_R_16BF, 0, true, HIPBLAS_OP_T, HIP_R_16BF};
        problem.biasType = HIP_R_16BF;
        problem.alpha    = 0.7f;
        ASSERT_NO_FATAL_FAILURE(expectGfx950Pick(problem, "wvSplitKrc_vllm_bf16_tn_n32_k512"));
        checkDefaultPicksUniform(problem);
    }

    // n below the 128-token tile.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnKrcF16_208x100x7168)
    {
        Problem problem{208, 100, 7168, HIP_R_16F, 0, false, HIPBLAS_OP_T, HIP_R_16F};
        ASSERT_NO_FATAL_FAILURE(expectGfx950Pick(problem, "wvSplitKrc_vllm_f16_tn_n128_k512"));
        checkDefaultPicksUniform(problem);
    }

    // The 16-token tile, whose workgroups take 64 rows: m not a multiple of 64,
    // n below the tile, and a bias of D's type with alpha 0.7.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnKrcF16BiasTail_1040x12x4096)
    {
        Problem problem{1040, 12, 4096, HIP_R_16F, 0, true, HIPBLAS_OP_T, HIP_R_16F};
        problem.biasType = HIP_R_16F;
        problem.alpha    = 0.7f;
        ASSERT_NO_FATAL_FAILURE(expectGfx950Pick(problem, "wvSplitKrc_vllm_f16_tn_n16_k512"));
        checkDefaultPicksUniform(problem);
    }

    // K blocks of 256 elements, with a bias of D's type and alpha 0.7.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnKrcBf16Bias_256x20x3584)
    {
        Problem problem{256, 20, 3584, HIP_R_16BF, 0, true, HIPBLAS_OP_T, HIP_R_16BF};
        problem.biasType = HIP_R_16BF;
        problem.alpha    = 0.7f;
        ASSERT_NO_FATAL_FAILURE(expectGfx950Pick(problem, "wvSplitKrc_vllm_bf16_tn_n32_k256"));
        checkDefaultPicksUniform(problem);
    }

    // Each wvSplitKrc kernel is the default pick for the matmul_skinny_krc_* shape
    // written for it, so a row change that moves one of those shapes to another
    // kernel fails here rather than leaving the kernel untested.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnKrcPicks)
    {
        const struct
        {
            int64_t     m, n, k;
            hipDataType type;
            const char* kernel;
        } cases[] = {
            {1024, 16, 4096, HIP_R_16BF, "wvSplitKrc_vllm_bf16_tn_n16_k512"},
            {256, 20, 3584, HIP_R_16BF, "wvSplitKrc_vllm_bf16_tn_n32_k256"},
            {272, 32, 7168, HIP_R_16BF, "wvSplitKrc_vllm_bf16_tn_n32_k512"},
            {128, 64, 2880, HIP_R_16BF, "wvSplitKrc_vllm_bf16_tn_n64_k256"},
            {512, 40, 7168, HIP_R_16BF, "wvSplitKrc_vllm_bf16_tn_n64_k512"},
            {256, 100, 5120, HIP_R_16BF, "wvSplitKrc_vllm_bf16_tn_n128_k512"},
            {1024, 16, 4096, HIP_R_16F, "wvSplitKrc_vllm_f16_tn_n16_k512"},
            {768, 32, 1024, HIP_R_16F, "wvSplitKrc_vllm_f16_tn_n32_k256"},
            {384, 20, 7168, HIP_R_16F, "wvSplitKrc_vllm_f16_tn_n32_k512"},
            {128, 64, 2880, HIP_R_16F, "wvSplitKrc_vllm_f16_tn_n64_k256"},
            {512, 40, 7168, HIP_R_16F, "wvSplitKrc_vllm_f16_tn_n64_k512"},
            {128, 128, 5120, HIP_R_16F, "wvSplitKrc_vllm_f16_tn_n128_k256"},
            {208, 100, 7168, HIP_R_16F, "wvSplitKrc_vllm_f16_tn_n128_k512"},
        };
        for(const auto& c : cases)
        {
            SCOPED_TRACE(c.kernel);
            ASSERT_NO_FATAL_FAILURE(expectGfx950Pick(
                {c.m, c.n, c.k, c.type, 0, false, HIPBLAS_OP_T, c.type}, c.kernel));
        }
    }

    // The arrival counters the kernel leaves in its stream's block of the
    // Stream-K flag table are clear for the next call.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnKrcF16Repeats_256x64x7168)
    {
        checkNamedAlgoRepeats({256, 64, 7168, HIP_R_16F, 0, false, HIPBLAS_OP_T, HIP_R_16F},
                              "wvSplitKrc_vllm_f16_tn_n64_k512");
    }

    // Two wvSplitKrc GEMMs with different K on two streams of one handle, with a
    // workspace each: how PyTorch shares a handle across streams. Their arrival
    // counters must not meet, so every call gives the D the GEMM gives alone, and
    // so does a call on the handle afterwards.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnKrcTwoStreamsOneHandle)
    {
        if(gpuArchName().rfind("gfx950", 0) != 0)
            GTEST_SKIP() << "wvSplitKrc is a gfx950 kernel";
        if(currentCUCount() != 256)
            GTEST_SKIP() << "The wvSplitKrc rows are for 256-CU gfx950";

        struct Handle
        {
            hipblasLtHandle_t h = nullptr;
            ~Handle()
            {
                if(h)
                    hipblasLtDestroy(h);
            }
        } handle;
        ASSERT_EQ(hipblasLtCreate(&handle.h), HIPBLAS_STATUS_SUCCESS);

        struct Gemm
        {
            int64_t                          m, n, k;
            const char*                      kernel;
            hipblasLtMatmulDesc_t            desc = nullptr;
            hipblasLtMatrixLayout_t          layA = nullptr, layB = nullptr, layD = nullptr;
            hipblasLtMatmulHeuristicResult_t pick{};
            hipStream_t                      stream = nullptr;
            void *                           a = nullptr, *b = nullptr, *ws = nullptr;
            std::vector<void*>               d;
            std::vector<uint16_t>            alone;

            ~Gemm()
            {
                for(void* p : d)
                    static_cast<void>(hipFree(p));
                for(void* p : {a, b, ws})
                    static_cast<void>(hipFree(p));
                if(stream)
                    static_cast<void>(hipStreamDestroy(stream));
                for(auto layout : {layA, layB, layD})
                    if(layout)
                        hipblasLtMatrixLayoutDestroy(layout);
                if(desc)
                    hipblasLtMatmulDescDestroy(desc);
            }
        };
        // 14 and 8 K blocks; together 254 workgroups, so both fit on the CUs at once.
        Gemm          gemms[2] = {{272, 32, 7168, "wvSplitKrc_vllm_bf16_tn_n32_k512"},
                                  {1024, 16, 4096, "wvSplitKrc_vllm_bf16_tn_n16_k512"}};
        constexpr int kCalls   = 32;

        std::mt19937                       rng(5126);
        std::uniform_int_distribution<int> value(-1, 1);
        auto                               bf16Values = [&](size_t count) {
            std::vector<uint16_t> bits(count);
            for(auto& x : bits)
            {
                const hip_bfloat16 v(static_cast<float>(value(rng)));
                std::memcpy(&x, &v, sizeof(x));
            }
            return bits;
        };

        const hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        for(auto& g : gemms)
        {
            ASSERT_EQ(hipblasLtMatmulDescCreate(&g.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          g.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          g.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&g.layA, HIP_R_16BF, g.k, g.m, g.k),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&g.layB, HIP_R_16BF, g.k, g.n, g.k),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&g.layD, HIP_R_16BF, g.m, g.n, g.m),
                      HIPBLAS_STATUS_SUCCESS);

            hipblasLtMatmulPreference_t pref = nullptr;
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            const uint64_t budget = kWorkspaceBytes;
            hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &budget, sizeof(budget));
            int        returned = 0;
            const auto status   = hipblasLtMatmulAlgoGetHeuristic(
                handle.h, g.desc, g.layA, g.layB, g.layD, g.layD, pref, 1, &g.pick, &returned);
            hipblasLtMatmulPreferenceDestroy(pref);
            ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(returned, 1);
            hipblasLtMatmulAlgo_t algo = g.pick.algo;
            const std::string     name = hipblaslt_ext::getSolutionNameFromAlgo(handle.h, algo);
            ASSERT_EQ(name.rfind(g.kernel, 0), 0u)
                << "The default pick is " << name << ", not " << g.kernel;

            const auto a = bf16Values(static_cast<size_t>(g.k * g.m));
            const auto b = bf16Values(static_cast<size_t>(g.k * g.n));
            ASSERT_EQ(hipMalloc(&g.a, a.size() * sizeof(uint16_t)), hipSuccess);
            ASSERT_EQ(hipMalloc(&g.b, b.size() * sizeof(uint16_t)), hipSuccess);
            ASSERT_EQ(hipMemcpy(g.a, a.data(), a.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(g.b, b.data(), b.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMalloc(&g.ws, g.pick.workspaceSize), hipSuccess);
            for(int call = 0; call <= kCalls; ++call)
            {
                void* d = nullptr;
                ASSERT_EQ(hipMalloc(&d, static_cast<size_t>(g.m * g.n) * sizeof(uint16_t)),
                          hipSuccess);
                g.d.push_back(d);
            }
            ASSERT_EQ(hipStreamCreate(&g.stream), hipSuccess);
        }

        const float alpha = 1.0f, beta = 0.0f;
        auto        launch = [&](Gemm& g, void* d) {
            hipblasLtMatmulAlgo_t algo = g.pick.algo;
            return hipblasLtMatmul(handle.h,
                                   g.desc,
                                   &alpha,
                                   g.a,
                                   g.layA,
                                   g.b,
                                   g.layB,
                                   &beta,
                                   d,
                                   g.layD,
                                   d,
                                   g.layD,
                                   &algo,
                                   g.ws,
                                   g.pick.workspaceSize,
                                   g.stream);
        };
        auto readD = [](const Gemm& g, void* d) {
            std::vector<uint16_t> host(static_cast<size_t>(g.m * g.n));
            EXPECT_EQ(
                hipMemcpy(host.data(), d, host.size() * sizeof(uint16_t), hipMemcpyDeviceToHost),
                hipSuccess);
            return host;
        };

        for(auto& g : gemms)
        {
            ASSERT_EQ(launch(g, g.d[0]), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipStreamSynchronize(g.stream), hipSuccess);
            g.alone = readD(g, g.d[0]);
        }

        for(int call = 1; call <= kCalls; ++call)
            for(auto& g : gemms)
                ASSERT_EQ(launch(g, g.d[call]), HIPBLAS_STATUS_SUCCESS);
        for(auto& g : gemms)
            ASSERT_EQ(hipStreamSynchronize(g.stream), hipSuccess);
        for(auto& g : gemms)
        {
            int wrong = 0;
            for(int call = 1; call <= kCalls; ++call)
                wrong += readD(g, g.d[call]) != g.alone;
            EXPECT_EQ(wrong, 0) << g.kernel << ": " << wrong << " of " << kCalls
                                << " calls running beside the other GEMM gave another D";
        }

        // Counters left set would break every later call on the handle.
        for(auto& g : gemms)
        {
            ASSERT_EQ(hipMemset(g.d[0], 0, static_cast<size_t>(g.m * g.n) * sizeof(uint16_t)),
                      hipSuccess);
            ASSERT_EQ(launch(g, g.d[0]), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipStreamSynchronize(g.stream), hipSuccess);
            EXPECT_TRUE(readD(g, g.d[0]) == g.alone)
                << g.kernel << " gives another D after the calls on two streams";
        }
    }

    // OCP FP6 code of halves / 2. Every |halves| <= 8 is exact in both E2M3 and E3M2.
    uint8_t fp6Code(int halves, bool e3m2)
    {
        const int manBits = e3m2 ? 2 : 3;
        const int bias    = e3m2 ? 3 : 1;
        for(int code = 0; code < 32; ++code)
        {
            const int    exp = code >> manBits;
            const int    man = code & ((1 << manBits) - 1);
            const double value
                = std::ldexp(exp ? (1 << manBits) + man : man, std::max(exp, 1) - bias - manBits);
            if(value * 2 == std::abs(halves))
                return static_cast<uint8_t>(code | (halves < 0 ? 0x20 : 0));
        }
        ADD_FAILURE() << halves << " / 2 has no FP6 code";
        return 0;
    }

    // 6-bit LSB-first packing of one K-contiguous row.
    void packFp6Row(uint8_t* dst, const uint8_t* codes, size_t k)
    {
        std::memset(dst, 0, k * 6 / 8);
        for(size_t idx = 0; idx < k; ++idx)
        {
            const size_t bit = 6 * idx;
            dst[bit / 8] |= static_cast<uint8_t>(codes[idx] << (bit % 8));
            if(bit % 8 > 2)
                dst[bit / 8 + 1] |= static_cast<uint8_t>(codes[idx] >> (8 - bit % 8));
        }
    }

    struct MXFp6Case
    {
        const char* name;
        hipDataType type;
        int64_t     k;
        const char* gfx950Pick;
        bool        tiledB;
        int64_t     m = 4096;
    };

    // gtest's default printer dumps the raw bytes, padding included, which valgrind flags.
    void PrintTo(const MXFp6Case& c, std::ostream* os)
    {
        *os << "{name=" << c.name << " type=" << c.type << " k=" << c.k
            << " gfx950Pick=" << c.gfx950Pick << " tiledB=" << c.tiledB << " m=" << c.m << "}";
    }

    // The gfx950 chips the MXFP6 128x4 kernels are registered for: MI350X and MI355X.
    bool onMXFp6RegisteredChip()
    {
        int device = 0;
        int chipId = 0;
        return gpuArchName().rfind("gfx950", 0) == 0 && hipGetDevice(&device) == hipSuccess
               && hipDeviceGetAttribute(&chipId, hipDeviceAttributePciChipId, device) == hipSuccess
               && (chipId == 0x75a0 || chipId == 0x75a3);
    }

    constexpr const char* kMXFp6ChipSkip
        = "The MXFP6 128x4 kernels are registered for gfx950 chips 0x75a0 and 0x75a3 only";

    class RowUniformityMXFp6_smoke : public ::testing::TestWithParam<MXFp6Case>
    {
    };

    // Round to nearest even of x, exact in double and in the normal bf16 range.
    uint16_t bf16BitsRne(double x)
    {
        if(x == 0)
            return std::signbit(x) ? 0x8000 : 0;
        int          exp     = 0;
        const double scaled  = std::frexp(std::abs(x), &exp) * 256;
        double       rounded = std::floor(scaled);
        if(scaled - rounded > 0.5 || (scaled - rounded == 0.5 && std::fmod(rounded, 2) != 0))
            rounded += 1;
        const float value = static_cast<float>(std::copysign(std::ldexp(rounded, exp - 8), x));
        uint32_t    bits  = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return static_cast<uint16_t>(bits >> 16);
    }

    // The gfx950 MXFP6 custom kernels on the 128x4 scale layout, with A, and B when
    // tiledB is set, in the COL256_R128 data layout, declare uniformSummationOrder. They
    // need beta == 0, which the C heuristic never assumes, so the case goes through the
    // extension API. Every row of the transposed A
    // holds the same values, but each (row, K block) picks one of two encodings, v at
    // scale s or v / 2 at scale s + 1, so D is row-invariant only if each row's data and
    // scales are read from where the host layouts put them. Blocks 0 and K / 64 carry
    // large products that cancel; what they absorb of the small ones while pending
    // depends on the summation order, by more than D's bf16 precision.
    // A second run on the same data lowers those two blocks' scales into the small
    // range. Every partial sum is then exact in fp32 in any order, so sampled D must
    // equal the exact dot product rounded to bf16. The matmul_mx_fp6_tile128x4* entries
    // of matmul_gtest.yaml check all of D exactly, in the pre_checkin and nightly tiers.
    TEST_P(RowUniformityMXFp6_smoke, DefaultPickIsExactAndRowUniform)
    {
        const MXFp6Case&  c       = GetParam();
        const bool        e3m2    = c.type == HIP_R_6F_E3M2;
        const int64_t     m       = c.m;
        constexpr int64_t n       = 4096;
        const int64_t     k       = c.k;
        const int64_t     kBlocks = k / 32;
        constexpr int64_t large0  = 0;
        const int64_t     large1  = kBlocks / 2;
        constexpr int     one     = 127;
        // One kernel per registered K and B order: the pick must be the one built for them.
        const std::string kTag = "_" + std::to_string(m) + "x4096x" + std::to_string(k) + "_";
        auto              isExpectedPick = [&](const std::string& pick) {
            return pick.rfind(c.gfx950Pick, 0) == 0 && pick.find(kTag) != std::string::npos
                   && (pick.find("_Acanonical_") == std::string::npos) == c.tiledB;
        };

        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(!onMXFp6RegisteredChip())
            GTEST_SKIP() << kMXFp6ChipSkip;

        std::mt19937                       rng(0x6d786636u);
        std::uniform_int_distribution<int> valueOf{-4, 4};
        std::uniform_int_distribution<int> smallScaleOf{one - 3, one};
        std::uniform_int_distribution<int> bitOf{0, 1};

        // Row values of A and their scales, and the rows of B, both K-contiguous.
        std::vector<int> aValue(k);
        for(auto& value : aValue)
            value = valueOf(rng);
        std::vector<int> aScale(kBlocks);
        for(auto& scale : aScale)
            scale = smallScaleOf(rng);
        aScale[large0] = aScale[large1] = one + 10;
        std::copy_n(aValue.begin() + large0 * 32, 32, aValue.begin() + large1 * 32);

        uint8_t codeOfHalves[17];
        for(int halves = -8; halves <= 8; ++halves)
            codeOfHalves[halves + 8] = fp6Code(halves, e3m2);
        ASSERT_FALSE(HasFailure());

        // B is packed, and tiled one 256-row block at a time when tiledB is set, which is
        // contiguous in the tiled layout; only the columns read below keep their values.
        constexpr int64_t    kProbeCols   = 64;
        const int64_t        sampleRows[] = {0, 1, 15, 16, 255, 256, 2047, m - 1};
        const int64_t        sampleCols[] = {0, 1, 63, 64, 255, 256, 2049, n - 1};
        const size_t         rowBytes     = k * 6 / 8;
        const size_t         blockBytes   = mx_tile128x4::kTileRows * rowBytes;
        std::vector<uint8_t> codes(k);
        std::vector<uint8_t> packedBlock(blockBytes);
        std::vector<int8_t>  colValues(k);
        std::vector<uint8_t> dataB(static_cast<size_t>(n) * rowBytes);
        std::vector<uint8_t> bScale(static_cast<size_t>(n * kBlocks));

        std::map<int64_t, std::vector<int8_t>> bValue;
        for(int64_t col = 0; col < n; ++col)
        {
            for(int64_t idx = 0; idx < k; ++idx)
                colValues[idx] = static_cast<int8_t>(valueOf(rng));
            for(int64_t idx = 0; idx < 32; ++idx)
                colValues[large1 * 32 + idx] = static_cast<int8_t>(-colValues[large0 * 32 + idx]);
            for(int64_t kb = 0; kb < kBlocks; ++kb)
                bScale[col * kBlocks + kb] = static_cast<uint8_t>(
                    kb == large0 || kb == large1 ? one + 10 : smallScaleOf(rng));
            if(col < kProbeCols
               || std::find(std::begin(sampleCols), std::end(sampleCols), col)
                      != std::end(sampleCols))
                bValue[col] = colValues;

            const int64_t blockRow = col % mx_tile128x4::kTileRows;
            for(int64_t idx = 0; idx < k; ++idx)
                codes[idx] = codeOfHalves[2 * colValues[idx] + 8];
            if(!c.tiledB)
            {
                packFp6Row(dataB.data() + col * rowBytes, codes.data(), k);
                continue;
            }
            packFp6Row(packedBlock.data() + blockRow * rowBytes, codes.data(), k);
            if(blockRow == mx_tile128x4::kTileRows - 1)
                mx_tile128x4::tileFp6Data(dataB.data() + (col - blockRow) * rowBytes,
                                          packedBlock.data(),
                                          mx_tile128x4::kTileRows,
                                          k);
        }

        // The device sums whole-block products, each exact; only the order in which the
        // blocks meet the fp32 accumulator can change D.
        bool orderMatters = false;
        for(int64_t col = 0; col < kProbeCols && !orderMatters; ++col)
        {
            std::vector<float> blockSums(kBlocks);
            for(int64_t kb = 0; kb < kBlocks; ++kb)
            {
                int dot = 0;
                for(int64_t idx = kb * 32; idx < kb * 32 + 32; ++idx)
                    dot += aValue[idx] * bValue[col][idx];
                blockSums[kb] = static_cast<float>(
                    std::ldexp(dot, aScale[kb] + bScale[col * kBlocks + kb] - 2 * one));
            }
            float forward = 0.0f;
            float reverse = 0.0f;
            for(int64_t kb = 0; kb < kBlocks; ++kb)
            {
                forward += blockSums[kb];
                reverse += blockSums[kBlocks - 1 - kb];
            }
            orderMatters = hip_bfloat16{forward}.data != hip_bfloat16{reverse}.data;
        }
        ASSERT_TRUE(orderMatters) << "Forward and reverse block orders agree in bf16 for every "
                                     "probed column, so this fill cannot detect an order change";

        // Both encodings of A's row, packed: a block is a whole 24-byte group, so a row is
        // assembled group by group from one or the other.
        std::vector<uint8_t> packedAtScale(rowBytes);
        std::vector<uint8_t> packedHalved(rowBytes);
        for(int64_t idx = 0; idx < k; ++idx)
            codes[idx] = codeOfHalves[2 * aValue[idx] + 8];
        packFp6Row(packedAtScale.data(), codes.data(), k);
        for(int64_t idx = 0; idx < k; ++idx)
            codes[idx] = codeOfHalves[aValue[idx] + 8];
        packFp6Row(packedHalved.data(), codes.data(), k);

        std::vector<uint8_t> tiledA(static_cast<size_t>(m) * rowBytes);
        std::vector<uint8_t> scalesA(static_cast<size_t>(m * kBlocks));
        for(int64_t row = 0; row < m; ++row)
        {
            const int64_t blockRow = row % mx_tile128x4::kTileRows;
            for(int64_t kb = 0; kb < kBlocks; ++kb)
            {
                const bool halved = bitOf(rng) != 0;
                std::memcpy(packedBlock.data() + blockRow * rowBytes + kb * 24,
                            (halved ? packedHalved : packedAtScale).data() + kb * 24,
                            24);
                scalesA[row * kBlocks + kb] = static_cast<uint8_t>(aScale[kb] + (halved ? 1 : 0));
            }
            if(blockRow == mx_tile128x4::kTileRows - 1)
                mx_tile128x4::tileFp6Data(tiledA.data() + (row - blockRow) * rowBytes,
                                          packedBlock.data(),
                                          mx_tile128x4::kTileRows,
                                          k);
        }
        packedBlock = {};

        using roc::hostnumerics::amd_gpu_layout::MxScaleStoragePlan;
        const auto planA    = MxScaleStoragePlan::tile128x4({size_t(m), size_t(kBlocks)});
        const auto planB    = MxScaleStoragePlan::tile128x4({size_t(n), size_t(kBlocks)});
        const auto shuffled = [](std::span<const uint8_t> scales, const MxScaleStoragePlan& plan) {
            const auto bytes = std::as_bytes(scales);
            return copyMxScaleStorageToPhysicalLayout(bytes.data(), bytes.size(), plan);
        };
        const auto shuffledA = shuffled(scalesA, planA);
        const auto shuffledB = shuffled(bScale, planB);

        // The exact run: the large blocks at the small range's top scale, so every block
        // product is a multiple of 2^-6 of magnitude at most 512.
        for(int64_t row = 0; row < m; ++row)
            for(const int64_t kb : {large0, large1})
                scalesA[row * kBlocks + kb] -= 10;
        for(int64_t col = 0; col < n; ++col)
            for(const int64_t kb : {large0, large1})
                bScale[col * kBlocks + kb] -= 10;
        aScale[large0] = aScale[large1] = one;
        const auto exactShuffledA       = shuffled(scalesA, planA);
        const auto exactShuffledB       = shuffled(bScale, planB);
        scalesA.clear();
        scalesA.shrink_to_fit();

        // Exact D of each sampled column in units of 2^-6; every row of A has the same
        // values. Sum |product| < 2^24 bounds every fp32 partial sum below 2^18, so the
        // device result in any summation order is the exact sum.
        std::map<int64_t, int64_t> exactSum;
        for(const int64_t col : sampleCols)
        {
            int64_t sum    = 0;
            int64_t absSum = 0;
            for(int64_t kb = 0; kb < kBlocks; ++kb)
            {
                int64_t dot = 0;
                for(int64_t idx = kb * 32; idx < kb * 32 + 32; ++idx)
                    dot += aValue[idx] * bValue[col][idx];
                const int shift = aScale[kb] + bScale[col * kBlocks + kb] - 2 * one + 6;
                ASSERT_TRUE(shift >= 0 && shift <= 6) << "block " << kb << " shift " << shift;
                sum += dot * (int64_t(1) << shift);
                absSum += std::abs(dot) * (int64_t(1) << shift);
            }
            ASSERT_LT(absSum, int64_t(1) << 24)
                << "Column " << col << " can round in fp32, so the exact check does not hold";
            exactSum[col] = sum;
        }

        void* dA         = nullptr;
        void* dB         = nullptr;
        void* dScaleA    = nullptr;
        void* dScaleB    = nullptr;
        void* dD         = nullptr;
        void* dWorkspace = nullptr;
        auto  release    = [&] {
            for(void* ptr : {dA, dB, dScaleA, dScaleB, dD, dWorkspace})
                static_cast<void>(hipFree(ptr));
        };
        if(hipMalloc(&dA, tiledA.size()) != hipSuccess || hipMalloc(&dB, dataB.size()) != hipSuccess
           || hipMalloc(&dScaleA, shuffledA.size()) != hipSuccess
           || hipMalloc(&dScaleB, shuffledB.size()) != hipSuccess
           || hipMalloc(&dD, static_cast<size_t>(m * n) * sizeof(uint16_t)) != hipSuccess
           || hipMalloc(&dWorkspace, kWorkspaceBytes) != hipSuccess)
        {
            release();
            GTEST_SKIP() << "hipMalloc failed: not enough device memory";
        }
        const bool uploaded
            = hipMemcpy(dA, tiledA.data(), tiledA.size(), hipMemcpyHostToDevice) == hipSuccess
              && hipMemcpy(dB, dataB.data(), dataB.size(), hipMemcpyHostToDevice) == hipSuccess
              && hipMemcpy(dScaleA, shuffledA.data(), shuffledA.size(), hipMemcpyHostToDevice)
                     == hipSuccess
              && hipMemcpy(dScaleB, shuffledB.data(), shuffledB.size(), hipMemcpyHostToDevice)
                     == hipSuccess;

        hipblasLtHandle_t handle = nullptr;
        hipStream_t       stream = nullptr;
        if(!uploaded || hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS
           || hipStreamCreate(&stream) != hipSuccess)
        {
            if(handle)
                hipblasLtDestroy(handle);
            release();
            FAIL() << "Upload, hipblasLt handle or stream creation failed";
        }

        std::vector<uint16_t> hostD(static_cast<size_t>(m * n));
        std::vector<uint16_t> exactD(static_cast<size_t>(m * n));
        {
            const float alpha = 1.0f;
            const float beta  = 0.0f;

            hipblaslt_ext::GemmProblemType problemType(HIPBLAS_OP_T,
                                                       HIPBLAS_OP_N,
                                                       c.type,
                                                       c.type,
                                                       HIP_R_16BF,
                                                       HIP_R_16BF,
                                                       HIPBLAS_COMPUTE_32F);
            problemType.setOrderA(HIPBLASLT_ORDER_COL256_R128_EXT);
            if(c.tiledB)
                problemType.setOrderB(HIPBLASLT_ORDER_COL256_R128_EXT);
            hipblaslt_ext::GemmEpilogue epilogue;
            epilogue.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
            epilogue.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
            hipblaslt_ext::GemmInputs inputs;
            inputs.setA(dA);
            inputs.setB(dB);
            inputs.setC(dD);
            inputs.setD(dD);
            inputs.setAlpha(&alpha);
            inputs.setBeta(&beta);
            inputs.setScaleA(dScaleA);
            inputs.setScaleB(dScaleB);

            hipblaslt_ext::Gemm gemm(handle,
                                     HIPBLAS_OP_T,
                                     HIPBLAS_OP_N,
                                     c.type,
                                     c.type,
                                     HIP_R_16BF,
                                     HIP_R_16BF,
                                     HIPBLAS_COMPUTE_32F);

            hipblaslt_ext::GemmPreference preference;
            preference.setMaxWorkspaceBytes(kWorkspaceBytes);
            preference.setUniformSummationOrder(1);
            std::vector<hipblasLtMatmulHeuristicResult_t> picks;
            hipblasLtMatmulAlgo_t                         algo{};
            size_t                                        workspaceBytes = 0;

            const bool picked
                = gemm.setProblem(m,
                                  n,
                                  k,
                                  1,
                                  k,
                                  k,
                                  m,
                                  m,
                                  k * m,
                                  k * n,
                                  m * n,
                                  m * n,
                                  epilogue,
                                  inputs,
                                  problemType)
                      == HIPBLAS_STATUS_SUCCESS
                  && gemm.algoGetHeuristic(1, preference, picks) == HIPBLAS_STATUS_SUCCESS
                  && !picks.empty();
            std::string pick = picked
                                   ? hipblaslt_ext::getSolutionNameFromAlgo(handle, picks[0].algo)
                                   : std::string("<none>");
            if(picked)
                algo = picks[0].algo;
            const bool ran
                = picked && isExpectedPick(pick)
                  && gemm.isAlgoSupported(algo, workspaceBytes) == HIPBLAS_STATUS_SUCCESS
                  && workspaceBytes <= kWorkspaceBytes
                  && gemm.initialize(algo, dWorkspace) == HIPBLAS_STATUS_SUCCESS
                  && gemm.run(stream) == HIPBLAS_STATUS_SUCCESS
                  && hipStreamSynchronize(stream) == hipSuccess
                  && hipMemcpy(
                         hostD.data(), dD, hostD.size() * sizeof(uint16_t), hipMemcpyDeviceToHost)
                         == hipSuccess;
            EXPECT_TRUE(isExpectedPick(pick)) << "The default pick is " << pick << ", not a "
                                              << c.gfx950Pick << "*" << kTag << "* kernel";
            EXPECT_TRUE(ran || !isExpectedPick(pick)) << pick << " was picked but could not be run";
            const bool ranExact
                = ran
                  && hipMemcpy(dScaleA,
                               exactShuffledA.data(),
                               exactShuffledA.size(),
                               hipMemcpyHostToDevice)
                         == hipSuccess
                  && hipMemcpy(dScaleB,
                               exactShuffledB.data(),
                               exactShuffledB.size(),
                               hipMemcpyHostToDevice)
                         == hipSuccess
                  && gemm.run(stream) == HIPBLAS_STATUS_SUCCESS
                  && hipStreamSynchronize(stream) == hipSuccess
                  && hipMemcpy(
                         exactD.data(), dD, exactD.size() * sizeof(uint16_t), hipMemcpyDeviceToHost)
                         == hipSuccess;
            EXPECT_TRUE(ranExact || !ran) << pick << " could not be run with the exact scales";
        }
        static_cast<void>(hipStreamDestroy(stream));
        hipblasLtDestroy(handle);
        release();
        if(HasFailure())
            return;

        // Column-major D: every row equals row 0 exactly when every column is constant.
        int64_t badRow = -1;
        int64_t badCol = -1;
        for(int64_t col = 0; col < n && badRow < 0; ++col)
        {
            const uint16_t* column = hostD.data() + col * m;
            for(int64_t row = 1; row < m; ++row)
                if(column[row] != column[0])
                {
                    badRow = row;
                    badCol = col;
                    break;
                }
        }
        EXPECT_EQ(badRow, -1) << "D(" << badRow << ", " << badCol << ") differs bitwise from D(0, "
                              << badCol << ") with uniform summation order enabled";
        EXPECT_NE(std::count(hostD.begin(), hostD.begin() + m * n, hostD[0]),
                  static_cast<std::ptrdiff_t>(m * n))
            << "D is constant, so the fill did not reach the output";

        int mismatches = 0;
        for(const int64_t col : sampleCols)
        {
            const uint16_t expected
                = bf16BitsRne(std::ldexp(static_cast<double>(exactSum[col]), -6));
            for(const int64_t row : sampleRows)
            {
                const uint16_t actual = exactD[col * m + row];
                if(actual != expected && ++mismatches <= 8)
                    ADD_FAILURE() << "Exact run: D(" << row << ", " << col << ") = 0x" << std::hex
                                  << actual << ", exact sum rounded to bf16 = 0x" << expected
                                  << std::dec;
            }
        }
        EXPECT_EQ(mismatches, 0) << "sampled outputs differ from the exact sum";
    }

    // Every kernel in the quick tier, so every pull request on a registered chip runs
    // each of them.
    INSTANTIATE_TEST_SUITE_P(
        RowUniformity,
        RowUniformityMXFp6_smoke,
        ::testing::Values(
            MXFp6Case{"E2M3_K2048", HIP_R_6F_E2M3, 2048, "rocke_gemm_mx_e2m3_e2m3_", true},
            MXFp6Case{"E3M2_K2048", HIP_R_6F_E3M2, 2048, "rocke_gemm_mx_e3m2_e3m2_", true},
            MXFp6Case{
                "E2M3_K2048_CanonicalB", HIP_R_6F_E2M3, 2048, "rocke_gemm_mx_e2m3_e2m3_", false},
            MXFp6Case{
                "E3M2_K2048_CanonicalB", HIP_R_6F_E3M2, 2048, "rocke_gemm_mx_e3m2_e3m2_", false},
            MXFp6Case{
                "E2M3_M32768_K6144", HIP_R_6F_E2M3, 6144, "rocke_gemm_mx_e2m3_e2m3_", true, 32768},
            MXFp6Case{
                "E3M2_M32768_K6144", HIP_R_6F_E3M2, 6144, "rocke_gemm_mx_e3m2_e3m2_", true, 32768},
            MXFp6Case{"E2M3_K65536", HIP_R_6F_E2M3, 65536, "rocke_gemm_mx_e2m3_e2m3_", true},
            MXFp6Case{
                "E2M3_K65536_CanonicalB", HIP_R_6F_E2M3, 65536, "rocke_gemm_mx_e2m3_e2m3_", false},
            MXFp6Case{"E3M2_K65536", HIP_R_6F_E3M2, 65536, "rocke_gemm_mx_e3m2_e3m2_", true},
            MXFp6Case{"E2M3_K131584", HIP_R_6F_E2M3, 131584, "rocke_gemm_mx_e2m3_e2m3_", true},
            MXFp6Case{"E3M2_K131584", HIP_R_6F_E3M2, 131584, "rocke_gemm_mx_e3m2_e3m2_", true}),
        [](const ::testing::TestParamInfo<MXFp6Case>& info) {
            return std::string(info.param.name);
        });

    struct MXFp6SelectionCase
    {
        const char* name;
        hipDataType type;
        int64_t     k;
        bool        tiledB;
        float       alpha;
        float       beta;
        bool        hasKernel;
    };

    // gtest's default printer dumps the raw bytes, padding included, which valgrind flags.
    void PrintTo(const MXFp6SelectionCase& c, std::ostream* os)
    {
        *os << "{name=" << c.name << " type=" << c.type << " k=" << c.k << " tiledB=" << c.tiledB
            << " alpha=" << c.alpha << " beta=" << c.beta << " hasKernel=" << c.hasKernel << "}";
    }

    class RowUniformityMXFp6Selection_smoke
        : public ::testing::TestWithParam<MXFp6SelectionCase>
    {
    };

    // The kernels do not bound their loads and stores, so only their predicates keep
    // another problem away from them: a problem one predicate rejects gets no solution.
    // Nothing is launched.
    TEST_P(RowUniformityMXFp6Selection_smoke, OnlyRegisteredProblemsHaveASolution)
    {
        const MXFp6SelectionCase& c = GetParam();
        constexpr int64_t         m = 4096;
        constexpr int64_t         n = 4096;

        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        if(!onMXFp6RegisteredChip())
            GTEST_SKIP() << kMXFp6ChipSkip;

        void*             storage = nullptr;
        hipblasLtHandle_t handle  = nullptr;
        ASSERT_EQ(hipMalloc(&storage, 256), hipSuccess);
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        hipblaslt_ext::GemmProblemType problemType(HIPBLAS_OP_T,
                                                   HIPBLAS_OP_N,
                                                   c.type,
                                                   c.type,
                                                   HIP_R_16BF,
                                                   HIP_R_16BF,
                                                   HIPBLAS_COMPUTE_32F);
        problemType.setOrderA(HIPBLASLT_ORDER_COL256_R128_EXT);
        if(c.tiledB)
            problemType.setOrderB(HIPBLASLT_ORDER_COL256_R128_EXT);
        hipblaslt_ext::GemmEpilogue epilogue;
        epilogue.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
        epilogue.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
        hipblaslt_ext::GemmInputs inputs;
        inputs.setA(storage);
        inputs.setB(storage);
        inputs.setC(storage);
        inputs.setD(storage);
        inputs.setAlpha(&c.alpha);
        inputs.setBeta(&c.beta);
        inputs.setScaleA(storage);
        inputs.setScaleB(storage);

        hipblaslt_ext::Gemm           gemm(handle,
                                 HIPBLAS_OP_T,
                                 HIPBLAS_OP_N,
                                 c.type,
                                 c.type,
                                 HIP_R_16BF,
                                 HIP_R_16BF,
                                 HIPBLAS_COMPUTE_32F);
        hipblaslt_ext::GemmPreference preference;
        preference.setMaxWorkspaceBytes(kWorkspaceBytes);
        std::vector<hipblasLtMatmulHeuristicResult_t> picks;
        EXPECT_EQ(gemm.setProblem(m,
                                  n,
                                  c.k,
                                  1,
                                  c.k,
                                  c.k,
                                  m,
                                  m,
                                  c.k * m,
                                  c.k * n,
                                  m * n,
                                  m * n,
                                  epilogue,
                                  inputs,
                                  problemType),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(gemm.algoGetHeuristic(8, preference, picks), HIPBLAS_STATUS_SUCCESS);
        if(c.hasKernel)
        {
            ASSERT_FALSE(picks.empty());
            EXPECT_EQ(
                hipblaslt_ext::getSolutionNameFromAlgo(handle, picks[0].algo).rfind("rocke_", 0),
                0u);
        }
        else
        {
            for(auto& pick : picks)
                ADD_FAILURE() << "Unexpected solution "
                              << hipblaslt_ext::getSolutionNameFromAlgo(handle, pick.algo);
        }

        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipFree(storage), hipSuccess);
    }

    INSTANTIATE_TEST_SUITE_P(
        RowUniformity,
        RowUniformityMXFp6Selection_smoke,
        ::testing::Values(
            MXFp6SelectionCase{"E2M3_K65536", HIP_R_6F_E2M3, 65536, true, 1.0f, 0.0f, true},
            MXFp6SelectionCase{"E2M3_K131072", HIP_R_6F_E2M3, 131072, true, 1.0f, 0.0f, false},
            MXFp6SelectionCase{"E2M3_K32768", HIP_R_6F_E2M3, 32768, true, 1.0f, 0.0f, false},
            MXFp6SelectionCase{"E2M3_K65536_Alpha2", HIP_R_6F_E2M3, 65536, true, 2.0f, 0.0f, false},
            MXFp6SelectionCase{"E2M3_K65536_Beta1", HIP_R_6F_E2M3, 65536, true, 1.0f, 1.0f, false},
            MXFp6SelectionCase{
                "E3M2_K65536_CanonicalB", HIP_R_6F_E3M2, 65536, false, 1.0f, 0.0f, false},
            MXFp6SelectionCase{
                "E2M3_K131584_CanonicalB", HIP_R_6F_E2M3, 131584, false, 1.0f, 0.0f, false}),
        [](const ::testing::TestParamInfo<MXFp6SelectionCase>& info) {
            return std::string(info.param.name);
        });

    // The algo of the registered E2M3 kernel at K = 65536, reused for a problem one of
    // its predicates rejects (another K, alpha != 1), is refused by the ext and the C
    // API before anything launches.
    class RowUniformityMXFp6AlgoReuse_smoke : public ::testing::Test
    {
    protected:
        static constexpr int64_t m           = 4096;
        static constexpr int64_t n           = 4096;
        static constexpr int64_t kRegistered = 65536;

        hipblasLtHandle_t handle    = nullptr;
        void*             a         = nullptr;
        void*             b         = nullptr;
        void*             d         = nullptr;
        void*             scaleA    = nullptr;
        void*             scaleB    = nullptr;
        void*             workspace = nullptr;
        const size_t      dBytes    = m * n * sizeof(uint16_t);

        void SetUp() override
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";
            if(!onMXFp6RegisteredChip())
                GTEST_SKIP() << kMXFp6ChipSkip;

            // Sized for the registered K, the largest these cases use: 6-bit elements and
            // one scale byte per 32 elements of K.
            const size_t operandBytes = m * kRegistered * 6 / 8;
            const size_t scaleBytes   = m * kRegistered / 32;
            for(auto [ptr, bytes] : {std::pair{&a, operandBytes},
                                     std::pair{&b, operandBytes},
                                     std::pair{&scaleA, scaleBytes},
                                     std::pair{&scaleB, scaleBytes}})
            {
                ASSERT_EQ(hipMalloc(ptr, bytes), hipSuccess);
                ASSERT_EQ(hipMemset(*ptr, 0, bytes), hipSuccess);
            }
            ASSERT_EQ(hipMalloc(&d, dBytes), hipSuccess);
            ASSERT_EQ(hipMalloc(&workspace, kWorkspaceBytes), hipSuccess);
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(handle)
                EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
            for(void* p : {a, b, d, scaleA, scaleB, workspace})
                if(p)
                    EXPECT_EQ(hipFree(p), hipSuccess);
        }

        // Fills D with a pattern a GEMM of zero inputs does not write, so a launch shows.
        void poisonD()
        {
            ASSERT_EQ(hipMemset(d, 0x7f, dBytes), hipSuccess);
        }

        bool dUntouched()
        {
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            std::vector<uint8_t> host(dBytes);
            EXPECT_EQ(hipMemcpy(host.data(), d, dBytes, hipMemcpyDeviceToHost), hipSuccess);
            return std::all_of(host.begin(), host.end(), [](uint8_t byte) { return byte == 0x7f; });
        }

        hipblasStatus_t setExtProblem(hipblaslt_ext::Gemm& gemm, int64_t k, const float* alpha)
        {
            static const float             beta = 0.0f;
            hipblaslt_ext::GemmProblemType problemType(HIPBLAS_OP_T,
                                                       HIPBLAS_OP_N,
                                                       HIP_R_6F_E2M3,
                                                       HIP_R_6F_E2M3,
                                                       HIP_R_16BF,
                                                       HIP_R_16BF,
                                                       HIPBLAS_COMPUTE_32F);
            problemType.setOrderA(HIPBLASLT_ORDER_COL256_R128_EXT);
            problemType.setOrderB(HIPBLASLT_ORDER_COL256_R128_EXT);
            hipblaslt_ext::GemmEpilogue epilogue;
            epilogue.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
            epilogue.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
            hipblaslt_ext::GemmInputs inputs;
            inputs.setA(a);
            inputs.setB(b);
            inputs.setC(d);
            inputs.setD(d);
            inputs.setAlpha(alpha);
            inputs.setBeta(&beta);
            inputs.setScaleA(scaleA);
            inputs.setScaleB(scaleB);
            return gemm.setProblem(
                m, n, k, 1, k, k, m, m, k * m, k * n, m * n, m * n, epilogue, inputs, problemType);
        }

        hipblaslt_ext::Gemm makeGemm()
        {
            return hipblaslt_ext::Gemm(handle,
                                       HIPBLAS_OP_T,
                                       HIPBLAS_OP_N,
                                       HIP_R_6F_E2M3,
                                       HIP_R_6F_E2M3,
                                       HIP_R_16BF,
                                       HIP_R_16BF,
                                       HIPBLAS_COMPUTE_32F);
        }

        hipblasLtMatmulAlgo_t registeredAlgo()
        {
            const float                                   alpha = 1.0f;
            hipblaslt_ext::Gemm                           gemm  = makeGemm();
            hipblaslt_ext::GemmPreference                 preference;
            std::vector<hipblasLtMatmulHeuristicResult_t> picks;
            preference.setMaxWorkspaceBytes(kWorkspaceBytes);
            EXPECT_EQ(setExtProblem(gemm, kRegistered, &alpha), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(gemm.algoGetHeuristic(1, preference, picks), HIPBLAS_STATUS_SUCCESS);
            if(picks.empty())
            {
                ADD_FAILURE() << "No solution for the registered problem";
                return {};
            }
            EXPECT_EQ(
                hipblaslt_ext::getSolutionNameFromAlgo(handle, picks[0].algo).rfind("rocke_", 0),
                0u);
            return picks[0].algo;
        }

        hipblasStatus_t cMatmul(int64_t k, float alpha, const hipblasLtMatmulAlgo_t& algo)
        {
            const float              beta   = 0.0f;
            const hipblasOperation_t opA    = HIPBLAS_OP_T;
            const hipblasOperation_t opB    = HIPBLAS_OP_N;
            const int32_t            order  = HIPBLASLT_ORDER_COL256_R128_EXT;
            const uint32_t           mode   = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
            hipblasLtMatmulDesc_t    desc   = nullptr;
            hipblasLtMatrixLayout_t  la     = nullptr;
            hipblasLtMatrixLayout_t  lb     = nullptr;
            hipblasLtMatrixLayout_t  ld     = nullptr;
            hipblasStatus_t          status = HIPBLAS_STATUS_INTERNAL_ERROR;
            if(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F)
                   == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA))
                      == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB))
                      == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode))
                      == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode))
                      == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scaleA, sizeof(scaleA))
                      == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatmulDescSetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scaleB, sizeof(scaleB))
                      == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatrixLayoutCreate(&la, HIP_R_6F_E2M3, k, m, k) == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatrixLayoutCreate(&lb, HIP_R_6F_E2M3, k, n, k) == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatrixLayoutCreate(&ld, HIP_R_16BF, m, n, m) == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatrixLayoutSetAttribute(
                      la, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order))
                      == HIPBLAS_STATUS_SUCCESS
               && hipblasLtMatrixLayoutSetAttribute(
                      lb, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order))
                      == HIPBLAS_STATUS_SUCCESS)
            {
                status = hipblasLtMatmul(handle,
                                         desc,
                                         &alpha,
                                         a,
                                         la,
                                         b,
                                         lb,
                                         &beta,
                                         d,
                                         ld,
                                         d,
                                         ld,
                                         &algo,
                                         workspace,
                                         kWorkspaceBytes,
                                         nullptr);
            }
            for(auto* layout : {la, lb, ld})
                if(layout)
                    hipblasLtMatrixLayoutDestroy(layout);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            return status;
        }
    };

    TEST_F(RowUniformityMXFp6AlgoReuse_smoke, ExtApiRefusesAlgoForAnotherProblem)
    {
        const hipblasLtMatmulAlgo_t algo = registeredAlgo();
        if(HasFailure())
            return;
        const float one = 1.0f;
        const float two = 2.0f;

        hipblaslt_ext::Gemm gemm = makeGemm();
        ASSERT_EQ(setExtProblem(gemm, kRegistered, &one), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(gemm.initialize(algo, workspace), HIPBLAS_STATUS_SUCCESS);

        ASSERT_EQ(setExtProblem(gemm, 32768, &one), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(gemm.initialize(algo, workspace), HIPBLAS_STATUS_INVALID_VALUE);

        ASSERT_EQ(setExtProblem(gemm, kRegistered, &two), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(gemm.initialize(algo, workspace), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(RowUniformityMXFp6AlgoReuse_smoke, CApiRefusesAlgoForAnotherProblem)
    {
        const hipblasLtMatmulAlgo_t algo = registeredAlgo();
        if(HasFailure())
            return;

        EXPECT_EQ(cMatmul(kRegistered, 1.0f, algo), HIPBLAS_STATUS_SUCCESS);

        poisonD();
        EXPECT_EQ(cMatmul(32768, 1.0f, algo), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(cMatmul(kRegistered, 2.0f, algo), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_TRUE(dUntouched()) << "a refused algo launched";
    }

    // The five gfx950 skinny MXFP8 TN kernels declare uniformSummationOrder.
    // Each case is a shard key that routes to one of them, once per orientation
    // the shard routes it in (the VALU kernel takes skinny n only); f8 E4M3 A
    // and B, pre-swizzled E8M0 scales, bf16 D.
    TEST_F(RowUniformity_pre_checkin, SkinnyTnMxfp8_1152x4x5120)
    {
        checkDefaultPicksUniform(
            {1152, 4, 5120, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    TEST_F(RowUniformity_pre_checkin, SkinnyTnMxfp8_4x1152x5120)
    {
        checkDefaultPicksUniform(
            {4, 1152, 5120, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    TEST_F(RowUniformity_pre_checkin, SkinnyTnMxfp8_16384x3x25600)
    {
        checkDefaultPicksUniform(
            {16384, 3, 25600, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    TEST_F(RowUniformity_pre_checkin, SkinnyTnMxfp8_2x32768x14336)
    {
        checkDefaultPicksUniform(
            {2, 32768, 14336, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    TEST_F(RowUniformity_pre_checkin, SkinnyTnMxfp8_10240x1x5120)
    {
        checkDefaultPicksUniform(
            {10240, 1, 5120, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    TEST_F(RowUniformity_pre_checkin, SkinnyTnMxfp8_4096x4x1280)
    {
        checkDefaultPicksUniform(
            {4096, 4, 1280, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    TEST_F(RowUniformity_pre_checkin, SkinnyTnMxfp8_4x4096x1280)
    {
        checkDefaultPicksUniform(
            {4, 4096, 1280, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    TEST_F(RowUniformity_pre_checkin, SkinnyTnMxfp8_3x16384x25600)
    {
        checkDefaultPicksUniform(
            {3, 16384, 25600, HIP_R_8F_E4M3, 0, false, HIPBLAS_OP_T, HIP_R_16BF});
    }

    // Measured non-uniform on gfx950 with the default heuristic path.
    TEST_F(RowUniformity_pre_checkin, Regression_6144x5120x8192)
    {
        checkRowUniformity({6144, 5120, 8192});
    }

    TEST_F(RowUniformity_pre_checkin, Regression_3072x3072x12288)
    {
        checkRowUniformity({3072, 3072, 12288});
    }

    // Uniform at baseline, so these skip unless an enumerated algorithm breaks
    // uniformity; they are controls for the two regression shapes above.
    TEST_F(RowUniformity_pre_checkin, Control_4096x4096x8192)
    {
        checkRowUniformity({4096, 4096, 8192});
    }

    TEST_F(RowUniformity_pre_checkin, Control_8192x8192x8192)
    {
        checkRowUniformity({8192, 8192, 8192});
    }

    // Covers the repair itself rather than the refusal: every enumerated
    // solution whose metadata says it staggers is checked, against the outcome
    // that metadata implies.
    TEST_F(RowUniformity_pre_checkin, ClampRepaired_6144x5120x8192)
    {
        checkClampRepairedSolutions({6144, 5120, 8192});
    }

    // =======================================================================
    // StreamK split: the packing mirror and the row-uniformity predicate.
    //
    // Pure integer arithmetic over (tiles, itersPerTile, grid, skFullTiles,
    // forceDPOnly), so these need no GPU and run on every architecture. They
    // call the same two functions generateSingleCall() packs from and
    // checkUniformSummationOrder() decides from, so a drift between the gate
    // and the packer would fail here rather than silently weakening the
    // guarantee.
    // =======================================================================

    struct SplitCase
    {
        const char* name;
        size_t      tiles;
        size_t      itersPerTile;
        size_t      grid;
        int         skFullTiles;
        bool        forceDPOnly;
        uint32_t    skTiles;
        uint32_t    skItersPerWG;
        uint32_t    extraIters;
        bool        rowUniform;
        bool        perTileExtraIters = false;
    };

    const SplitCase kSplitCases[] = {
        // Newly admitted: the grid is an exact multiple of the tile count and
        // the multiplier divides the iterations per tile, so every tile is cut
        // into equal chunks at identical offsets.
        {"MultipleGridHalfTile", 100, 128, 200, 1, false, 100, 64, 0, true},
        {"MultipleGridQuarterTile", 16, 32, 64, 1, false, 16, 8, 0, true},

        // GridEqualsTiles: every WG writes one whole SK tile, no DP region.
        // GridDividesTiles is mixed two-tile DP+SK (skTiles == grid < tiles).
        // gfx950 does not store the SK half when workspace is skipped
        // (tiles % grid == 0), so the predicate refuses it.
        {"GridEqualsTiles", 256, 64, 256, 1, false, 256, 64, 0, true},
        {"GridDividesTiles", 512, 64, 256, 1, false, 256, 64, 0, false},

        // extraIters == 0 and skTiles == tiles, but the chunk length does not
        // divide the tile length, so some tiles are split and others are not.
        {"ChunkStraddlesTiles", 288, 64, 192, 1, false, 288, 96, 0, false},
        {"ChunkLongerThanTile", 300, 64, 256, 1, false, 300, 75, 0, false},

        // Chunks come in two lengths under the global first-E mapping.
        {"RaggedChunks", 100, 100, 300, 1, false, 100, 33, 100, false},
        {"MultipleGridRaggedChunks", 16, 30, 64, 1, false, 16, 7, 32, false},

        // T=4, I=17, g=8 = T*F with F=2 and F does not divide I. Without the
        // capability the global mapping is non-uniform; with it, every tile
        // gets the same (9,8) fold signature.
        {"PerTileExtraIters_T4I17G8_NoCap", 4, 17, 8, 1, false, 4, 8, 4, false, false},
        {"PerTileExtraIters_T4I17G8_Cap", 4, 17, 8, 1, false, 4, 8, 4, true, true},

        // Same all-partial remainder shape as MultipleGridRaggedChunks, but the
        // capability admits it.
        {"MultipleGridRaggedChunks_Cap", 16, 30, 64, 1, false, 16, 7, 32, true, true},

        // The three grids that matter around the StreamKFlagElements (2048)
        // bound, for tiles=100 I=256. 2048 is what clamping a selected grid
        // down to the bound produces, and it is not a multiple of the tile
        // count, so the packer lands on ragged chunks and the predicate refuses
        // it -- which is why the bound is a constraint on grid selection rather
        // than a correction applied after it. 1600 is the largest uniform grid
        // at or below the bound and is accepted. The all-full grid is accepted
        // even above the bound: tiles % grid == 0 leaves no partial tiles, so
        // the launch never takes the flag protocol.
        {"FlagClampedGridNotRowUniform", 100, 256, 2048, 1, false, 100, 12, 1024, false},
        {"FlagBoundedGridRowUniform", 100, 256, 1600, 1, false, 100, 16, 0, true},
        {"AllFullGridAboveFlagBound", 4096, 16, 4096, 1, false, 4096, 16, 0, true},

        // TENSILE_STREAMK_FULL_TILES=0 is the only way to reach a non-empty
        // data-parallel region alongside equally cut StreamK tiles. Those two
        // populations have different fold signatures, so skTiles == tiles is
        // what refuses it -- extraIters is 0 here and the chunk length does
        // divide the tile length.
        {"FullTilesZeroMixedRegions", 320, 64, 256, 0, false, 64, 16, 0, false},

        // StreamKForceDPOnly keeps every tile whole. Accepted today, and the
        // predicate must not regress it: skItersPerWG is 0, so both of the
        // other accept clauses are false.
        {"ForceDataParallelOnly", 300, 64, 256, 1, true, 0, 0, 0, true},

        // Grouped GEMM calls the gate with a default-constructed
        // StreamKSettings. The helper must not divide by zero; the gate
        // refuses the launch on grid == 0 before ever consulting the split.
        {"ZeroGrid", 300, 64, 0, 1, false, 0, 0, 0, true},
    };

    class RowUniformityStreamKSplit_pre_checkin : public ::testing::TestWithParam<SplitCase>
    {
    };

    TEST_P(RowUniformityStreamKSplit_pre_checkin, MirrorsPackingAndDecidesUniformity)
    {
        const SplitCase& c = GetParam();

        const TensileLite::StreamK::Static::Split split
            = TensileLite::StreamK::Static::computeSplit(
                c.tiles, c.itersPerTile, c.grid, c.skFullTiles, c.forceDPOnly);

        EXPECT_EQ(split.args.skTiles, c.skTiles) << "packed skTiles";
        EXPECT_EQ(split.args.itersPerWG, c.skItersPerWG) << "packed SKItersPerWG";
        EXPECT_EQ(split.extraIters, c.extraIters)
            << "skTiles*itersPerTile - SKItersPerWG*skGrid, the leftover the kernel recomputes";

        // The per-tile extra-iters mapping runs only under uniform summation order, so
        // the mode term is pinned on and c.perTileExtraIters stays the variable.
        EXPECT_EQ(TensileLite::StreamK::Static::isRowUniform(split,
                                                             c.tiles,
                                                             c.itersPerTile,
                                                             c.grid,
                                                             c.perTileExtraIters,
                                                             /*uniformSummationOrder=*/true),
                  c.rowUniform)
            << "tiles=" << c.tiles << " itersPerTile=" << c.itersPerTile << " grid=" << c.grid
            << " skFullTiles=" << c.skFullTiles << " forceDPOnly=" << c.forceDPOnly
            << " perTileExtraIters=" << c.perTileExtraIters
            << " -> skTiles=" << split.args.skTiles << " skItersPerWG=" << split.args.itersPerWG
            << " extraIters=" << split.extraIters;
    }

    INSTANTIATE_TEST_SUITE_P(RowUniformity,
                             RowUniformityStreamKSplit_pre_checkin,
                             ::testing::ValuesIn(kSplitCases),
                             [](const ::testing::TestParamInfo<SplitCase>& info) {
                                 return std::string(info.param.name);
                             });

    // Host mirror of StreamK.py skAssignItersPerTile for T=4, I=17, g=8
    // (F=2 does not divide I; each tile gets a (9,8) fold).
    TEST(RowUniformityPerTileExtraIters_pre_checkin, PerTileStartEndMatchesFormula)
    {
        constexpr size_t tiles        = 4;
        constexpr size_t itersPerTile = 17;
        constexpr size_t skGrid       = 8;
        // Expected WG owners for iterations 0..67 under the per-tile column.
        const int expectedWg[68] = {
            0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
            6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7};

        for(size_t w = 0; w < skGrid; ++w)
        {
            const auto range
                = TensileLite::StreamK::Static::workgroupIterRange(w,
                                                                   tiles,
                                                                   itersPerTile,
                                                                   skGrid,
                                                                   /*perTileCapable=*/true,
                                                                   /*uniformSummationOrder=*/true);
            for(size_t it = range.start; it < range.end; ++it)
            {
                ASSERT_LT(it, size_t{68});
                EXPECT_EQ(expectedWg[it], static_cast<int>(w))
                    << "iter " << it << " start=" << range.start << " end=" << range.end;
            }
        }

        // Without the capability, the same shape stays on the global first-E
        // mapping and is not row-uniform.
        const auto split
            = TensileLite::StreamK::Static::computeSplit(tiles, itersPerTile, skGrid, 1, false);
        EXPECT_FALSE(TensileLite::StreamK::Static::isRowUniform(split,
                                                                tiles,
                                                                itersPerTile,
                                                                skGrid,
                                                                /*perTileCapable=*/false,
                                                                /*uniformSummationOrder=*/true));
        EXPECT_TRUE(TensileLite::StreamK::Static::isRowUniform(split,
                                                               tiles,
                                                               itersPerTile,
                                                               skGrid,
                                                               /*perTileCapable=*/true,
                                                               /*uniformSummationOrder=*/true));
        // Capability alone is not enough: with the mode off the kernel still runs the
        // global first-E mapping.
        EXPECT_FALSE(TensileLite::StreamK::Static::isRowUniform(split,
                                                                tiles,
                                                                itersPerTile,
                                                                skGrid,
                                                                /*perTileCapable=*/true,
                                                                /*uniformSummationOrder=*/false));

        // When I % F == 0 the per-tile mapping must match the global E==0 path.
        constexpr size_t evenI = 16;
        for(size_t w = 0; w < skGrid; ++w)
        {
            const auto perTile = TensileLite::StreamK::Static::workgroupIterRange(
                w, tiles, evenI, skGrid, /*perTileCapable=*/true,
                /*uniformSummationOrder=*/true);
            const auto global = TensileLite::StreamK::Static::workgroupIterRange(
                w, tiles, evenI, skGrid, /*perTileCapable=*/false,
                /*uniformSummationOrder=*/true);
            EXPECT_EQ(perTile.start, global.start) << "w=" << w;
            EXPECT_EQ(perTile.end, global.end) << "w=" << w;
        }
    }

    // Stream-K must not cut K inside a scale epoch.
    //
    // A dual-period MXFP8 kernel reuses one 256-K scale fetch across several
    // 128-K data iterations and picks the phase within the epoch from a
    // compile-time constant, so a workgroup handed a range that starts partway
    // through one silently applies the wrong half of every scale. Both mappings
    // therefore hand their leftover out in whole epochs, and the property the
    // kernel depends on is that every start is a multiple of the granularity.
    //
    // Checked here rather than in a GEMM config because the Tests/common client
    // launches with a grid equal to the tile count, which never splits K; it
    // takes a forced grid to make a kernel reach a ragged range at all.
    TEST(RowUniformityScaleEpoch_pre_checkin, EveryWorkgroupStartsOnAKUnit)
    {
        constexpr size_t g = 2; // 256-K epoch over a 128-K DepthU

        // Shapes whose unquantised SKItersPerWG is odd, which is exactly when
        // the historical mapping lands a workgroup mid-epoch.
        struct Shape
        {
            size_t tiles;
            size_t itersPerTile;
            size_t grid;
        };
        const Shape shapes[] = {
            {1, 64, 3},    {1, 64, 7},     {1, 64, 9},     {1, 64, 11},
            {576, 4, 448}, {576, 8, 320},  {576, 16, 512}, {256, 64, 448},
            {4, 16, 3},    {12, 8, 5},     {48, 12, 7},
        };

        for(const Shape& s : shapes)
        {
            const size_t total = s.tiles * s.itersPerTile;
            SCOPED_TRACE("tiles=" + std::to_string(s.tiles) + " itersPerTile="
                         + std::to_string(s.itersPerTile) + " grid=" + std::to_string(s.grid));

            for(bool perTile : {false, true})
            {
                size_t covered = 0;
                for(size_t w = 0; w < s.grid; ++w)
                {
                    const auto range = TensileLite::StreamK::Static::workgroupIterRange(
                        w, s.tiles, s.itersPerTile, s.grid, perTile,
                        /*uniformSummationOrder=*/true, g);

                    EXPECT_EQ(range.start % g, size_t{0})
                        << "w=" << w << " perTile=" << perTile << " start=" << range.start;
                    EXPECT_LE(range.start, range.end) << "w=" << w;
                    covered += range.end - range.start;
                }
                // Quantising must not drop or duplicate work.
                EXPECT_EQ(covered, total) << "perTile=" << perTile;
            }

            // The packed stride is itself a whole number of units, so the
            // device's w*W term cannot land mid-epoch either, and the leftover
            // it distributes is a whole number of units.
            const TensileLite::StreamK::Static::Split split = TensileLite::StreamK::Static::computeSplit(
                s.tiles, s.itersPerTile, s.grid, /*skFullTiles=*/1, /*forceDPOnly=*/false, g);
            EXPECT_EQ(split.args.itersPerWG % g, size_t{0}) << "packed SKItersPerWG";
            EXPECT_EQ(split.extraIters % g, size_t{0}) << "leftover";
        }
    }

    // A tile whose K is not a whole number of units is the case the quantum
    // exists for, and the one a quantised stride alone does not cover: tile t
    // begins at t*itersPerTile, which is odd for odd t. Padding each tile to a
    // whole unit in the flat space moves every tile start onto a unit boundary,
    // so the leftover is a whole number of units in every tile at once.
    //
    // The padded iterations are not work. This replays the device's per-tile
    // clamp (skTileIndex caps the local end at the real itersPerTile) and
    // checks that each real iteration is claimed exactly once and the padding
    // by nobody.
    TEST(RowUniformityScaleEpoch_pre_checkin, PartialUnitTileStaysQuantised)
    {
        constexpr size_t g = 2;

        const size_t oddIters[] = {1, 3, 5, 15, 33};
        const size_t tiles[]    = {1, 4, 17, 576};
        const size_t grids[]    = {1, 2, 3, 8, 320};

        for(size_t i : oddIters)
            for(size_t t : tiles)
                for(size_t grid : grids)
                {
                    SCOPED_TRACE("tiles=" + std::to_string(t) + " itersPerTile="
                                 + std::to_string(i) + " grid=" + std::to_string(grid));

                    const size_t padded = TensileLite::StreamK::paddedItersPerTile(i, g);
                    EXPECT_EQ(padded % g, size_t{0});
                    EXPECT_GE(padded, i);
                    EXPECT_LT(padded - i, g);

                    const auto split = TensileLite::StreamK::Static::computeSplit(t, i, grid, 1, false, g);
                    EXPECT_EQ(split.args.itersPerWG % g, size_t{0}) << "packed SKItersPerWG";
                    EXPECT_EQ(split.extraIters % g, size_t{0}) << "leftover";

                    for(bool perTile : {false, true})
                    {
                        std::vector<int> claims(t * i, 0);
                        for(size_t w = 0; w < grid; ++w)
                        {
                            const auto r = TensileLite::StreamK::Static::workgroupIterRange(
                                w, t, i, grid, perTile, true, g);
                            EXPECT_EQ(r.start % g, size_t{0})
                                << "w=" << w << " perTile=" << perTile;
                            EXPECT_LE(r.start, r.end) << "w=" << w;

                            for(size_t f = r.start; f < r.end; ++f)
                            {
                                const size_t tile  = f / padded;
                                const size_t local = f % padded;
                                if(tile < t && local < i)
                                    claims[tile * i + local]++;
                            }
                        }
                        for(size_t n = 0; n < claims.size(); ++n)
                            EXPECT_EQ(claims[n], 1)
                                << "perTile=" << perTile << " tile=" << (n / i)
                                << " iter=" << (n % i);
                    }
                }
    }

    // Padding to one unit is no padding, so the flat space, the split and every
    // range stay exactly what they were before the unit existed.
    TEST(RowUniformityScaleEpoch_pre_checkin, UnitOnePadsNothing)
    {
        const size_t itersPerTile[] = {0, 1, 2, 7, 16, 33, 64, 257};
        for(size_t i : itersPerTile)
        {
            EXPECT_EQ(TensileLite::StreamK::paddedItersPerTile(i, 0), i);
            EXPECT_EQ(TensileLite::StreamK::paddedItersPerTile(i, 1), i);
        }
        EXPECT_EQ(TensileLite::StreamK::paddedItersPerTile(0, 2), size_t{0});
        EXPECT_EQ(TensileLite::StreamK::paddedItersPerTile(17, 2), size_t{18});
        EXPECT_EQ(TensileLite::StreamK::paddedItersPerTile(18, 2), size_t{18});
        EXPECT_EQ(TensileLite::StreamK::paddedItersPerTile(17, 4), size_t{20});
    }

    // Granularity one has to leave every existing kernel exactly as it was.
    TEST(RowUniformityScaleEpoch_pre_checkin, GranularityOneIsTheDefault)
    {
        const size_t tiles[]        = {1, 4, 17, 256, 576};
        const size_t itersPerTile[] = {1, 7, 16, 64};
        const size_t grids[]        = {1, 3, 8, 64, 448};

        for(size_t t : tiles)
            for(size_t i : itersPerTile)
                for(size_t grid : grids)
                {
                    const auto implicit = TensileLite::StreamK::Static::computeSplit(t, i, grid, 1, false);
                    const auto explicit1 = TensileLite::StreamK::Static::computeSplit(t, i, grid, 1, false, 1);
                    EXPECT_EQ(implicit.args.skTiles, explicit1.args.skTiles);
                    EXPECT_EQ(implicit.args.itersPerWG, explicit1.args.itersPerWG);
                    EXPECT_EQ(implicit.extraIters, explicit1.extraIters);

                    for(size_t w = 0; w < grid; ++w)
                        for(bool perTile : {false, true})
                        {
                            const auto a = TensileLite::StreamK::Static::workgroupIterRange(
                                w, t, i, grid, perTile, true);
                            const auto b = TensileLite::StreamK::Static::workgroupIterRange(
                                w, t, i, grid, perTile, true, 1);
                            EXPECT_EQ(a.start, b.start) << "t=" << t << " i=" << i
                                                        << " grid=" << grid << " w=" << w;
                            EXPECT_EQ(a.end, b.end);
                        }
                }
    }

    // =======================================================================
    // StreamK configurations that cannot be shown row-uniform.
    //
    // None of these is present in the tuned logic, so no problem shape can
    // produce them; they are exercised against a synthesised solution instead.
    // The surface used is uniformSummationOrderSupported(), which now resolves
    // StreamK / GSU / StaggerU the same way solve() does and admits only
    // launches the gate would accept (except a missing Synchronizer pointer).
    // Static obstacles still share one implementation with the gate. The
    // gate's split arithmetic is covered directly by the split cases above;
    // the tests below pin that selection drops the same configurations.
    // =======================================================================

    // A mock device rather than the real one: nothing below depends on the
    // hardware, and this keeps the cases running where there is no GPU.
    // persistentDynamicGrid is forced off so StreamK resolution stays on the
    // non-analytical path (plain AMDGPU has no origami hardware). The
    // AMDGPU constructor reads TENSILE_STREAMK_DYNAMIC_GRID (default 6 =
    // k_split_aware), so leaving the field at its post-construction value
    // would take getSKReduction into HipAMDGPU::analyticalHardware and abort.
    // The processor and CU count default to a 256-CU gfx950; the clustered
    // Stream-K (PLAV2) cases pass gfx1250, the architecture those kernels ship
    // for, at the CU counts of the parts they were validated on.
    TensileLite::AMDGPU probeHardware(
        TensileLite::AMDGPU::Processor processor    = TensileLite::AMDGPU::Processor::gfx950,
        int                            computeUnits = 256)
    {
        auto hardware = TensileLite::AMDGPU(processor, computeUnits, "row_uniformity_probe");
        hardware.persistentDynamicGrid = 0;
        return hardware;
    }

    // A minimal StreamK=3 solution that is accepted as it stands, so each case
    // below changes exactly one field and attributes the outcome to it.
    // GlobalAccumulation 4 (PartialsBuffer) and a runtime StaggerU keep the
    // predicate's other clauses satisfied.
    //
    // workGroupMapping and workGroupMappingXCC must stay off the origami
    // defaults (0 and -1): calculateAutoWGM, called from the shared launch
    // obstacle helper, would otherwise dereference HipAMDGPU::analyticalHardware
    // on this mock.
    std::shared_ptr<TensileLite::ContractionSolution> probeSolution()
    {
        auto solution                            = std::make_shared<TensileLite::ContractionSolution>();
        solution->kernelName                     = "row_uniformity_probe_kernel";
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::StreamK;
        solution->sizeMapping.workAssignment = TensileLite::StreamK::WorkAssignment::StaticGrid;
        solution->sizeMapping.streamKAtomic      = 0;

        solution->sizeMapping.macroTile          = TensileLite::dim3(128, 128, 1);
        solution->sizeMapping.workGroupSize      = TensileLite::dim3(256, 1, 1);
        solution->sizeMapping.threadTile         = TensileLite::dim3(1, 1, 1);
        solution->sizeMapping.depthU             = 256;
        solution->sizeMapping.matrixInstruction  = {32, 32, 128, 1};
        solution->sizeMapping.LocalSplitU        = 1;
        solution->sizeMapping.packBatchDims      = 0;
        solution->sizeMapping.workGroupMapping   = 1;
        solution->sizeMapping.workGroupMappingXCC = 0;
        solution->sizeMapping.staggerU           = 0;
        solution->sizeMapping.globalSplitU       = 1;
        solution->sizeMapping.globalAccumulation = 4;
        solution->internalArgsSupport.staggerU   = true;
        solution->problemType.mxScaleFormat      = 1;
        return solution;
    }

    TensileLite::ContractionProblemGemm probeProblem()
    {
        auto problem = TensileLite::ContractionProblemGemm::GEMM(
            false, false, 1024, 1024, 1024, 1024, 1024, 1024, 0.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setParams().setUniformSummationOrder(1);
        return problem;
    }

    bool admitsUniformSummationOrder(const TensileLite::ContractionSolution& solution,
                                     const TensileLite::Hardware&            hardware)
    {
        return solution.uniformSummationOrderSupported(probeProblem(), hardware);
    }

    TEST(RowUniformityStreamKRejection_pre_checkin, AdmitsTheProbeConfiguration)
    {
        const auto hardware = probeHardware();
        auto       solution = probeSolution();
        auto       problem  = probeProblem();

        ASSERT_EQ(hardware.persistentDynamicGrid, 0)
            << "probe AMDGPU must keep StreamK on the non-analytical path; "
               "plain AMDGPU has no origami hardware";
        ASSERT_NE(solution->sizeMapping.workGroupMapping, 0)
            << "workGroupMapping==0 would take the origami WGM path on this mock";
        ASSERT_NE(solution->sizeMapping.workGroupMappingXCC, -1)
            << "workGroupMappingXCC==-1 would take the origami WGMXCC path on this mock";

        // Selection now calls getSKReduction / getSKGrid. Those must not abort
        // on a plain AMDGPU (no analyticalHardware).
        EXPECT_EQ(solution->getSKReduction(problem, hardware), origami::reduction_t::tree);
        const size_t tiles = problem.getNumTiles(solution->sizeMapping, 1);
        ASSERT_GT(tiles, 0u);
        const size_t grid = solution->getSKGrid(problem, hardware, tiles, origami::reduction_t::tree);
        ASSERT_GT(grid, 0u);
        const size_t iters
            = std::max(size_t{1}, problem.getItersPerTile(solution->sizeMapping));
        const auto split = TensileLite::StreamK::Static::computeSplit(
            tiles,
            iters,
            grid,
            hardware.skFullTiles,
            solution->sizeMapping.isPersistentDataParallel());
        EXPECT_TRUE(
            TensileLite::StreamK::Static::isRowUniform(split,
                                                       tiles,
                                                       iters,
                                                       grid,
                                                       solution->internalArgsSupport.perTileExtraIters,
                                                       problem.getParams().uniformSummationOrder()))
            << "the unmodified probe must be launch-legal on the static split "
               "(tiles="
            << tiles << " grid=" << grid << " skTiles=" << split.args.skTiles
            << " skItersPerWG=" << split.args.itersPerWG << " extraIters=" << split.extraIters
            << "); the Synchronizer pointer is the one clause selection skips";

        EXPECT_TRUE(solution->uniformSummationOrderSupported(problem, hardware))
            << "The unmodified probe must be admitted, or the cases below cannot attribute a "
               "rejection to the single field they change";
    }

    // Rejection A. UseInitialStridesCD turns off optSingleColVgpr and
    // optSharedColVgpr, so the StreamK partials store stops being
    // coordinate-agnostic.
    TEST(RowUniformityStreamKRejection_pre_checkin, InitialStridesCD)
    {
        const auto hardware                       = probeHardware();
        auto       solution                       = probeSolution();
        solution->problemType.useInitialStridesCD = true;

        EXPECT_FALSE(admitsUniformSummationOrder(*solution, hardware))
            << "StreamK with UseInitialStridesCD must be refused";
    }

    // Rejection B. A packed index set in either output dimension has the same
    // effect on the store addressing. The public GEMM API always presents one
    // free index per operand, so PackBatchDims is the reachable half.
    TEST(RowUniformityStreamKRejection_pre_checkin, PackedC0IndexSet)
    {
        const auto hardware                  = probeHardware();
        auto       solution                  = probeSolution();
        solution->sizeMapping.packBatchDims = 0x1;

        EXPECT_FALSE(admitsUniformSummationOrder(*solution, hardware))
            << "StreamK with a packed C0 index set must be refused";
    }

    TEST(RowUniformityStreamKRejection_pre_checkin, PackedC1IndexSet)
    {
        const auto hardware                  = probeHardware();
        auto       solution                  = probeSolution();
        solution->sizeMapping.packBatchDims = 0x2;

        EXPECT_FALSE(admitsUniformSummationOrder(*solution, hardware))
            << "StreamK with a packed C1 index set must be refused";
    }

    // Rejection C. WorkGroup[2] > 1 with LocalSplitU == 1 is exactly
    // WaveSplitK, whose redundant-lane store mask does not cover the WS
    // partials store StreamK writes.
    TEST(RowUniformityStreamKRejection_pre_checkin, WaveSplitK)
    {
        const auto hardware                  = probeHardware();
        auto       solution                  = probeSolution();
        solution->sizeMapping.workGroupSize = TensileLite::dim3(256, 1, 16);
        solution->sizeMapping.LocalSplitU   = 1;

        EXPECT_FALSE(admitsUniformSummationOrder(*solution, hardware))
            << "StreamK with WaveSplitK must be refused";
    }

    // The same WorkGroup[2] with LocalSplitU carrying it is the ordinary
    // LocalSplitU configuration that 7,614 shipped solutions use, and it must
    // stay accepted: the two are mutually exclusive projections of one slot.
    TEST(RowUniformityStreamKRejection_pre_checkin, LocalSplitUIsNotWaveSplitK)
    {
        const auto hardware                  = probeHardware();
        auto       solution                  = probeSolution();
        solution->sizeMapping.workGroupSize = TensileLite::dim3(256, 1, 16);
        solution->sizeMapping.LocalSplitU   = 16;

        EXPECT_TRUE(admitsUniformSummationOrder(*solution, hardware))
            << "StreamK with LocalSplitU > 1 must stay admitted";
    }

    // WaveSplitK without StreamK never reaches a WS partials store, so the
    // guard must not touch it: all 22 shipped WaveSplitK solutions are
    // StreamK 0, and an unconditional form would refuse them for nothing.
    TEST(RowUniformityStreamKRejection_pre_checkin, WaveSplitKWithoutStreamK)
    {
        const auto hardware                  = probeHardware();
        auto       solution                  = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::None;
        solution->sizeMapping.workGroupSize = TensileLite::dim3(256, 1, 16);
        solution->sizeMapping.LocalSplitU   = 1;

        EXPECT_TRUE(admitsUniformSummationOrder(*solution, hardware))
            << "WaveSplitK without StreamK must stay admitted";
    }

    TEST(RowUniformityStreamKRejection_pre_checkin, HandwrittenCustomKernel)
    {
        const auto hardware              = probeHardware();
        auto       solution              = probeSolution();
        solution->customKernel.name      = "DummyCustomKernel";
        solution->customKernel.generated = false;
        solution->customKernel.macrotile = TensileLite::dim3(128, 128, 32);

        EXPECT_FALSE(admitsUniformSummationOrder(*solution, hardware))
            << "A handwritten custom kernel must be refused under uniform summation order";
    }

    // A handwritten kernel that declares uniformSummationOrder in its
    // custom.config (one that reduces every row of D in the same order, like the
    // wave-split-K skinny GEMMs) is admitted when nothing else in its launch
    // would break row uniformity.
    TEST(RowUniformityStreamKRejection_pre_checkin, HandwrittenCustomKernelDeclaringUniformOrder)
    {
        const auto hardware                           = probeHardware();
        auto       solution                           = probeSolution();
        solution->sizeMapping.tileProcessingStrategy  = TensileLite::TileProcessingStrategy::None;
        solution->customKernel.name                   = "DummyCustomKernel";
        solution->customKernel.generated              = false;
        solution->customKernel.macrotile              = TensileLite::dim3(128, 128, 32);
        solution->customKernel.uniformSummationOrder  = true;

        EXPECT_TRUE(admitsUniformSummationOrder(*solution, hardware))
            << "a handwritten custom kernel that declares uniform summation order must be admitted";
    }

    // SupportCustomStaggerU: False does not mean the kernel found its stagger
    // somewhere the clamp cannot reach. It means only that the host declines to
    // write the packed StaggerU field, which leaves it 0, and a generated
    // kernel reads StaggerU from that field and from nowhere else -- the
    // declared value survives code generation solely as an SGPR-pool sizing
    // input. So a generated kernel that declares a non-zero StaggerU with no
    // runtime StaggerU argument is reached by the clamp like any other, and
    // must stay admitted rather than being refused for nothing.
    TEST(RowUniformityStreamKRejection_pre_checkin, GeneratedKernelWithCompiledInStaggerU)
    {
        const auto hardware                    = probeHardware();
        auto       solution                    = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::None;
        solution->internalArgsSupport.staggerU = false;
        solution->sizeMapping.staggerU         = 16;
        auto problem                           = probeProblem();

        // The admission below is only meaningful because the clamp really does
        // settle this launch at StaggerU 0: it is the resolved value, not the
        // declared one, that decides whether the summation order is uniform.
        const int32_t autoWGM
            = std::get<0>(solution->calculateAutoWGM(problem, &hardware, /*skgrid=*/0));
        EXPECT_EQ(std::get<1>(solution->calculateAutoStaggerU(problem, &hardware, 0, autoWGM)), 0u)
            << "uniform summation order clamps resolved StaggerU to 0";

        EXPECT_TRUE(solution->uniformSummationOrderSupported(problem, hardware))
            << "a generated kernel takes StaggerU from the packed argument, so the clamp "
               "reaches it and a declared StaggerU must not refuse it";
    }

    // Uniform summation order turns StaggerU off whatever its mapping, and the
    // solution stays admitted because the clamp settles the launch. Mapping 1
    // staggers by the N tile index, which keeps rows uniform but not columns.
    TEST(RowUniformityStreamKRejection_pre_checkin, UsoTurnsStaggerOffForEveryMapping)
    {
        const auto hardware                    = probeHardware();
        auto       solution                    = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::None;
        solution->internalArgsSupport.staggerU = true;
        solution->sizeMapping.staggerUMapping  = 1;
        solution->sizeMapping.staggerU         = 16;
        auto problem                           = probeProblem();
        {
            // With the mode off the declared stagger survives, so the zeros
            // below are the clamp's doing and not the probe's.
            auto off = problem;
            off.setParams().setUniformSummationOrder(0);
            const int32_t autoWGM
                = std::get<0>(solution->calculateAutoWGM(off, &hardware, /*skgrid=*/0));
            const auto [mapping, stagger, shift]
                = solution->calculateAutoStaggerU(off, &hardware, 0, autoWGM);
            ASSERT_EQ(mapping, 1u);
            ASSERT_EQ(stagger, 16u);
        }
        {
            const int32_t autoWGM
                = std::get<0>(solution->calculateAutoWGM(problem, &hardware, /*skgrid=*/0));
            const auto [mapping, stagger, shift]
                = solution->calculateAutoStaggerU(problem, &hardware, 0, autoWGM);
            EXPECT_EQ(mapping, 0u);
            EXPECT_EQ(stagger, 0u);
            EXPECT_EQ(shift, 0u);
            EXPECT_TRUE(solution->uniformSummationOrderSupported(problem, hardware))
                << "mapping 1 is zeroed too, and the solution stays admitted";
        }

        auto remap = probeSolution();
        remap->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::None;
        remap->internalArgsSupport.staggerU   = true;
        remap->sizeMapping.staggerUMapping    = 0;
        remap->sizeMapping.staggerU           = 16;
        {
            const int32_t autoWGM
                = std::get<0>(remap->calculateAutoWGM(problem, &hardware, /*skgrid=*/0));
            const auto [mapping, stagger, shift]
                = remap->calculateAutoStaggerU(problem, &hardware, 0, autoWGM);
            EXPECT_EQ(mapping, 0u);
            EXPECT_EQ(stagger, 0u);
            EXPECT_TRUE(remap->uniformSummationOrderSupported(problem, hardware))
                << "mapping 0 is zeroed, and remains row-uniform";
        }
    }

    TEST(RowUniformityStreamKRejection_pre_checkin, StreamKWithoutPerTileDisablesStagger)
    {
        const auto hardware                             = probeHardware();
        auto       solution                             = probeSolution();
        auto       problem                              = probeProblem();
        solution->internalArgsSupport.perTileExtraIters = false;
        solution->sizeMapping.staggerUMapping           = 1;
        solution->sizeMapping.staggerU                  = 16;

        const size_t  grid    = solution->getSKGrid(problem,
                                                hardware,
                                                problem.getNumTiles(solution->sizeMapping, 1),
                                                solution->getSKReduction(problem, hardware));
        const int32_t autoWGM = std::get<0>(solution->calculateAutoWGM(problem, &hardware, grid));
        const auto [mapping, stagger, shift]
            = solution->calculateAutoStaggerU(problem, &hardware, grid, autoWGM);

        EXPECT_EQ(mapping, 0u);
        EXPECT_EQ(stagger, 0u);
        EXPECT_TRUE(solution->uniformSummationOrderSupported(problem, hardware))
            << "StreamK remains enabled, staggeru gets disabled";
    }

    // The per-tile extra-iters capability does not bring StaggerU back.
    TEST(RowUniformityStreamKRejection_pre_checkin, StreamKWithPerTileDisablesStagger)
    {
        const auto hardware                             = probeHardware();
        auto       solution                             = probeSolution();
        auto       problem                              = probeProblem();
        solution->internalArgsSupport.perTileExtraIters = true;
        solution->sizeMapping.staggerUMapping           = 1;
        solution->sizeMapping.staggerU                  = 16;

        const size_t  grid    = solution->getSKGrid(problem,
                                                hardware,
                                                problem.getNumTiles(solution->sizeMapping, 1),
                                                solution->getSKReduction(problem, hardware));
        const int32_t autoWGM = std::get<0>(solution->calculateAutoWGM(problem, &hardware, grid));
        const auto [mapping, stagger, shift]
            = solution->calculateAutoStaggerU(problem, &hardware, grid, autoWGM);

        EXPECT_EQ(mapping, 0u);
        EXPECT_EQ(stagger, 0u);
        EXPECT_EQ(shift, 0u);
        EXPECT_TRUE(solution->uniformSummationOrderSupported(problem, hardware))
            << "StreamK remains enabled, staggeru gets disabled";
    }

    // The other half of the same rule: frozen hand-written assembly can bake a
    // literal rotation into its main loop where no host-side clamp reaches, so
    // a compiled-in StaggerU there must still be refused.
    //
    // The kernel declares uniform summation order, so the CustomKernel clause
    // at the top of the predicate lets it through and the narrower
    // CompiledInStaggerU clause is the one that refuses it. Both are private,
    // so the public predicate cannot say which one objected -- what matters is
    // that this configuration never becomes admissible.
    TEST(RowUniformityStreamKRejection_pre_checkin, HandwrittenCustomKernelWithCompiledInStaggerU)
    {
        const auto hardware                    = probeHardware();
        auto       solution                    = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::None;
        solution->internalArgsSupport.staggerU = false;
        solution->sizeMapping.staggerU         = 16;
        solution->customKernel.name            = "DummyCustomKernel";
        solution->customKernel.generated       = false;
        solution->customKernel.uniformSummationOrder = true;
        auto problem                           = probeProblem();

        EXPECT_FALSE(solution->uniformSummationOrderSupported(problem, hardware))
            << "a hand-written custom kernel with a compiled-in StaggerU must be refused";
    }

    // The old selection filter skipped GSU when AdaptiveGemmGSUA was set, so a
    // kernel the launch gate would refuse (SingleBuffer GSU>1 that does not
    // adapt up to MultipleBuffer) could still win the heuristic. Selection
    // now resolves accumulation the same way solve() does.
    TEST(RowUniformityStreamKRejection_pre_checkin, AdaptiveGsuThatLaunchWouldReject)
    {
        const auto hardware                      = probeHardware();
        auto       solution                      = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::None;
        solution->sizeMapping.adaptiveGemmGSUA   = 1;
        solution->sizeMapping.globalAccumulation = 0;
        solution->sizeMapping.globalSplitU       = 4;
        auto problem                             = probeProblem();

        // 1024x1024x1024 / MT 128x128 / DepthU 256 → 64 tiles, 4 iters/tile,
        // GSU 4. AdaptiveGemmGSUA upgrades to MultipleBuffer only when
        // itersPerTile >= 64 or GSU >= 64, so this shape stays SingleBuffer.
        const uint32_t gsu = solution->calculateAutoGSU(problem, &hardware);
        ASSERT_EQ(gsu, 4u);
        ASSERT_EQ(problem.getAccumulation(hardware, solution->sizeMapping, gsu), 0u)
            << "this shape must stay on SingleBuffer so the test is about the old adaptive "
               "skip, not about an MB upgrade the launch gate would accept";

        EXPECT_FALSE(solution->uniformSummationOrderSupported(problem, hardware))
            << "Adaptive GSU that still resolves to SingleBuffer with GSU>1 must be refused "
               "at selection, not at the launch gate";
    }

    // SK4 does not take the static two-tile snap. On this mock device the
    // grid is the CU count (256) and the tile count is 64, so the launch
    // gate's divisibility check fails. Selection must drop it rather than
    // return it as a USO winner.
    TEST(RowUniformityStreamKRejection_pre_checkin, DynamicStreamKGridDoesNotDivideTiles)
    {
        const auto hardware           = probeHardware();
        auto       solution           = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::StreamK;
        solution->sizeMapping.workAssignment = TensileLite::StreamK::WorkAssignment::DynamicWorkQueue;
        auto problem                  = probeProblem();

        ASSERT_EQ(hardware.persistentDynamicGrid, 0);
        const size_t tiles = problem.getNumTiles(solution->sizeMapping, 1);
        ASSERT_EQ(tiles, 64u) << "1024x1024 with MT 128x128";
        const size_t grid
            = solution->getSKGrid(problem, hardware, tiles, origami::reduction_t::tree);
        ASSERT_EQ(grid, static_cast<size_t>(hardware.computeUnitCount))
            << "SK4 does not take the static two-tile USO snap; mock grid is the CU count";
        ASSERT_NE(tiles % grid, 0u)
            << "the launch gate refuses the dynamic-queue path when tiles % grid != 0";

        EXPECT_TRUE(solution->uniformSummationOrderSupported(problem, hardware))
            << "Dynamic-queue StreamK kernels support USO";
    }

    // The dynamic-queue path takes no USO grid snap, so nothing there selects a
    // grid under the flag bound. When the clamp fires on that path it rewrites
    // the grid to StreamKFlagElements, which need not divide the tile count --
    // and the gate must then refuse the launch rather than admit a split whose
    // rows would depend on the schedule. This is the fail-closed half of the
    // bound, and the reason the snap folds the bound in rather than relying on
    // the clamp to repair a grid after the fact.
    TEST(RowUniformityStreamKRejection_pre_checkin, FlagClampedDynamicGridFailsClosed)
    {
        auto hardware                 = probeHardware();
        hardware.persistentFixedGrid          = 4096;
        auto solution                 = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::StreamK;
        solution->sizeMapping.workAssignment = TensileLite::StreamK::WorkAssignment::DynamicWorkQueue;

        auto problem = TensileLite::ContractionProblemGemm::GEMM(
            false, false, 1280, 1280, 1024, 1280, 1280, 1280, 0.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setParams().setUniformSummationOrder(1);

        const size_t tiles = problem.getNumTiles(solution->sizeMapping, 1);
        ASSERT_EQ(tiles, 100u) << "1280x1280 with MT 128x128";
        ASSERT_GT(static_cast<size_t>(hardware.persistentFixedGrid),
                  static_cast<size_t>(TensileLite::StreamKFlagElements))
            << "the requested grid must be above the bound so the clamp is what fires";

        const size_t grid
            = solution->getSKGrid(problem, hardware, tiles, origami::reduction_t::tree);
        ASSERT_EQ(grid, static_cast<size_t>(TensileLite::StreamKFlagElements))
            << "SK4 takes no snap, so the flag clamp is the only thing that moves the grid";
        ASSERT_NE(tiles % grid, 0u) << "the clamped grid does not divide the tile count";

        EXPECT_TRUE(solution->uniformSummationOrderSupported(problem, hardware))
            << "Dynamic-queue StreamK kernels support USO";

        // Control: the refusal is the uniform-summation-order gate acting on
        // that grid, not some unrelated property of this mock solution.
        auto problemOff = problem;
        problemOff.setParams().setUniformSummationOrder(0);
        EXPECT_TRUE(solution->uniformSummationOrderSupported(problemOff, hardware))
            << "with the mode off the same configuration must still be selectable";
    }

    TEST(RowUniformityStreamKRejection_pre_checkin, FilterIsIdleWhenUniformSummationOrderIsOff)
    {
        const auto hardware           = probeHardware();
        auto       solution           = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::StreamK;
        solution->sizeMapping.workAssignment = TensileLite::StreamK::WorkAssignment::DynamicWorkQueue;
        auto problemOn                = probeProblem();
        auto problemOff               = probeProblem();
        problemOff.setParams().setUniformSummationOrder(0);

        EXPECT_TRUE(solution->uniformSummationOrderSupported(problemOn, hardware))
            << "Dynamic-queue StreamK kernels support USO";
        EXPECT_TRUE(solution->uniformSummationOrderSupported(problemOff, hardware))
            << "The selection filter must not drop kernels when uniform summation order is off";
    }

    TEST(RowUniformityStreamKRejection_pre_checkin, GroupedGemmStreamKGridIsZero)
    {
        const auto hardware = probeHardware();
        auto       solution = probeSolution();
        auto       problem  = probeProblem();
        problem.setGroupedGemm(true);

        EXPECT_FALSE(solution->uniformSummationOrderSupported(problem, hardware))
            << "Grouped GEMM packs skGrid == 0; a StreamK kernel must not win USO selection";
    }

    TEST(RowUniformityStreamKRejection_pre_checkin, GroupedGemmNonStreamKStillAdmitted)
    {
        const auto hardware           = probeHardware();
        auto       solution           = probeSolution();
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::None;
        auto problem                  = probeProblem();
        problem.setGroupedGemm(true);

        EXPECT_TRUE(solution->uniformSummationOrderSupported(problem, hardware))
            << "Grouped GEMM without StreamK must stay selectable when the rest of the "
               "launch is row-uniform";
    }

    // Rejection D. The MX cases are a conjunction over a guard, and the
    // non-rejections are as much the point as the rejection: a kernel-name
    // substring test for MX would refuse 2,065 shipped f32 StreamK solutions
    // whose _MX_ token comes from F32XdlMathOp=XFloat32, not from block
    // scaling.
    struct MXCase
    {
        const char* name;
        int         mxBlock;
        size_t      depthU;
        size_t      k;
        bool        rejected;
    };

    const MXCase kMXCases[] = {
        // Every shipped MX StreamK solution sits at DepthU 256 or 512.
        {"MXDepthU256", 32, 256, 1024, false},
        {"MXDepthU512", 32, 512, 1024, false},
        // Reachable through the generator's own validation for MX fp8, where
        // duUnit is numSubIterK(1) * MatrixInstK(128) * LocalSplitU(1) = 128.
        // Stream-K divides K in whole 256-K scale epochs there
        // (ContractionSolution::skKGranularity), so a cut cannot land inside a
        // granule: K=1024 is eight DepthU, four epochs.
        {"MXDepthU128EpochAligned", 32, 128, 1024, false},
        // An odd number of DepthU per tile used to be refused: the leftover
        // half-epoch forced the split back to single iterations, which let a
        // cut straddle a granule. The flat space is now measured in tiles
        // padded to a whole epoch (StreamK::paddedItersPerTile), so the quantum holds
        // whatever the tile's K is and the tile's own iteration count no
        // longer enters the audit.
        {"MXDepthU128EpochRagged", 32, 128, 896, false},
        // The guard must scope to MX problems and nothing else.
        {"NonMXDepthU128", 0, 128, 1024, false},
        {"NonMXDepthU16", 0, 16, 1024, false},
    };

    class RowUniformityStreamKMX_pre_checkin : public ::testing::TestWithParam<MXCase>
    {
    };

    TEST_P(RowUniformityStreamKMX_pre_checkin, GranuleAlignment)
    {
        const MXCase& c        = GetParam();
        const auto    hardware = probeHardware();

        auto solution                    = probeSolution();
        solution->problemType.mxBlockA   = c.mxBlock;
        solution->problemType.mxBlockB   = c.mxBlock;
        solution->sizeMapping.depthU     = c.depthU;

        // K decides how many DepthU a tile holds. A ragged count is carried by
        // the padding rather than by dropping the quantum, so it is admitted
        // alongside the aligned one; the parameter stays to pin that.
        auto problem = TensileLite::ContractionProblemGemm::GEMM(
            false, false, 1024, 1024, c.k, 1024, 1024, 1024, 0.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setParams().setUniformSummationOrder(1);

        EXPECT_EQ(!solution->uniformSummationOrderSupported(problem, hardware), c.rejected)
            << "mxBlock=" << c.mxBlock << " depthU=" << c.depthU << " k=" << c.k;
    }

    INSTANTIATE_TEST_SUITE_P(RowUniformity,
                             RowUniformityStreamKMX_pre_checkin,
                             ::testing::ValuesIn(kMXCases),
                             [](const ::testing::TestParamInfo<MXCase>& info) {
                                 return std::string(info.param.name);
                             });

    // The granule is derived for HostPreSwizzle, block size 32 and
    // MatrixInstK 128. Outside that envelope 256 is the wrong number rather
    // than a violated one, so the envelope is pinned too.
    TEST(RowUniformityStreamKRejection_pre_checkin, MXScaleFormatEnvelope)
    {
        const auto hardware                  = probeHardware();
        auto       solution                  = probeSolution();
        solution->problemType.mxBlockA      = 32;
        solution->problemType.mxBlockB      = 32;
        // Format 1 retains the HostPreSwizzle envelope. Format 2's TDM
        // iteration increments need no extra USO geometry check, independent
        // of this mock processor; kernel compatibility is checked separately.
        for(int format : {0, 1, 2, 3})
        {
            solution->problemType.mxScaleFormat = format;
            EXPECT_EQ(admitsUniformSummationOrder(*solution, hardware),
                      format == 1 || format == 2)
                << "MXScaleFormat=" << format;
        }
    }

    TEST(RowUniformityStreamKRejection_pre_checkin, MXMatrixInstKEnvelope)
    {
        const auto hardware                       = probeHardware();
        auto       solution                       = probeSolution();
        solution->problemType.mxBlockA           = 32;
        solution->problemType.mxBlockB           = 32;
        solution->sizeMapping.matrixInstruction = {32, 32, 64, 1};

        EXPECT_FALSE(admitsUniformSummationOrder(*solution, hardware))
            << "An MX MatrixInstK the granule derivation does not cover must be refused";
    }

    // =======================================================================
    // The newly admitted StreamK split regime, on hardware.
    // =======================================================================

    // What the host resolves for one (solution, problem) pair, recomputed with
    // the same functions solve() uses rather than with a model of them.
    struct StreamKResolution
    {
        bool                            streamK       = false;
        bool                            staticPacking = false;
        bool                            tree          = false;
        size_t                          tiles         = 0;
        size_t                          itersPerTile  = 0;
        size_t                          grid          = 0;
        TensileLite::StreamK::Static::Split split;
        bool                                rowUniform = false;
        // Row-uniform and refused by the pre-existing tiles % grid == 0 test,
        // i.e. exactly the regime this change adds.
        bool newlyAdmitted     = false;
        bool perTileExtraIters = false;
    };

    // The TensileLite problem matching what the runtime builds for the public
    // NN column-major GEMM the harness runs. workspaceSize is set explicitly:
    // the StreamK grid selector clamps the grid against it, so leaving it at 0
    // would collapse the grid to the tile count and quietly move every case
    // into the regime the gate already accepted.
    TensileLite::ContractionProblemGemm tensileProblemFor(const Problem& problem,
                                                         size_t         workspaceBytes)
    {
        const rocisa::DataType ab = problem.abType == HIP_R_32F ? rocisa::DataType::Float
                                                                : rocisa::DataType::BFloat16;
        const size_t           m  = static_cast<size_t>(problem.m);
        const size_t           n  = static_cast<size_t>(problem.n);
        const size_t           k  = static_cast<size_t>(problem.k);

        auto tensile = TensileLite::ContractionProblemGemm::GEMM_Strides(false,
                                                                        false,
                                                                        ab,
                                                                        ab,
                                                                        rocisa::DataType::Float,
                                                                        rocisa::DataType::Float,
                                                                        m,
                                                                        n,
                                                                        k,
                                                                        1,
                                                                        m,
                                                                        m * k,
                                                                        k,
                                                                        k * n,
                                                                        m,
                                                                        m * n,
                                                                        m,
                                                                        m * n,
                                                                        0.0);
        tensile.setComputeInputTypeA(ab);
        tensile.setComputeInputTypeB(ab);
        tensile.setAlphaType(rocisa::DataType::Float);
        tensile.setBetaType(rocisa::DataType::Float);
        tensile.setWorkspaceSize(workspaceBytes);
        tensile.setParams().setUniformSummationOrder(1);
        tensile.setParams().setSmCountTarget(problem.smCountTarget);
        if(problem.useBias)
        {
            // useBias=1: bias length along M (matches EPILOGUE_BIAS on NN GEMM).
            tensile.setUseBias(1);
            tensile.setBias(rocisa::DataType::Float,
                            static_cast<size_t>(problem.m),
                            /*stride=*/1);
        }
        return tensile;
    }

    StreamKResolution resolveStreamK(const TensileLite::ContractionSolution&    solution,
                                     const TensileLite::ContractionProblemGemm& tensile,
                                     const TensileLite::Hardware&               hardware)
    {
        StreamKResolution out;
        if(!solution.sizeMapping.isPersistent())
            return out;

        out.streamK = true;

        // Clustered Stream-K schedules spatial blocks and may switch parallel
        // reduction to tree or fall back to whole blocks, so read the launch
        // settings from resolvePersistentSettings().
        if(solution.usesStreamKSpatialCluster())
        {
            const auto  launch  = solution.resolvePersistentSettings(tensile, hardware);
            const auto& cluster = launch.clusterSchedule;
            out.staticPacking   = true;
            out.tree            = launch.reduction == origami::reduction_t::tree;
            out.tiles           = cluster.blocks;
            out.itersPerTile    = cluster.itersPerTile;
            out.grid            = launch.grid;
            if(!out.tree || out.grid == 0)
                return out;
            out.split             = cluster.split;
            out.perTileExtraIters = solution.internalArgsSupport.perTileExtraIters;
            out.rowUniform        = TensileLite::StreamK::Static::isRowUniform(
                out.split,
                out.tiles,
                out.itersPerTile,
                out.grid,
                out.perTileExtraIters,
                tensile.getParams().uniformSummationOrder(),
                solution.skKGranularity());
            out.newlyAdmitted
                = out.rowUniform && out.split.args.skTiles != 0 && out.tiles % out.grid != 0;
            return out;
        }

        const bool effectiveDynamic = solution.sizeMapping.workAssignment == TensileLite::StreamK::WorkAssignment::Hybrid
                                          ? solution.streamK5EffectiveDynamic(tensile, hardware)
                                          : false;
        out.staticPacking           = solution.sizeMapping.workAssignment == TensileLite::StreamK::WorkAssignment::StaticGrid
                                      || (solution.sizeMapping.workAssignment == TensileLite::StreamK::WorkAssignment::Hybrid && !effectiveDynamic);

        const origami::reduction_t reduction
            = effectiveDynamic ? origami::reduction_t::tree
                               : solution.getSKReduction(tensile, hardware);
        out.tree = reduction == origami::reduction_t::tree;

        out.tiles = tensile.getNumTiles(solution.sizeMapping, 1);
        out.itersPerTile
            = std::max(size_t{1}, tensile.getItersPerTile(solution.sizeMapping));
        out.grid = solution.getSKGrid(tensile, hardware, out.tiles, reduction);

        if(!out.staticPacking || !out.tree || out.grid == 0)
            return out;

        auto const* amdgpu = dynamic_cast<TensileLite::AMDGPU const*>(&hardware);
        out.split          = TensileLite::StreamK::Static::computeSplit(
            out.tiles,
            out.itersPerTile,
            out.grid,
            amdgpu != nullptr ? amdgpu->skFullTiles : 1,
            solution.sizeMapping.isPersistentDataParallel());
        out.perTileExtraIters = solution.internalArgsSupport.perTileExtraIters;
        out.rowUniform        = TensileLite::StreamK::Static::isRowUniform(
            out.split,
            out.tiles,
            out.itersPerTile,
            out.grid,
            out.perTileExtraIters,
            tensile.getParams().uniformSummationOrder());
        out.newlyAdmitted
            = out.rowUniform && out.split.args.skTiles != 0 && out.tiles % out.grid != 0;
        return out;
    }

    // A tall, narrow shape with a long K, which is what puts the tile count
    // below the CU count and lets the grid selector cut every tile into the
    // same number of chunks: grid = F * tiles for an integer F >= 2. When F
    // divides the iterations per tile, that is an even K-split (extraIters ==
    // 0). When it does not, leftover K-iters (extraIters != 0) stay
    // tile-symmetric if the kernel redistributes extras within each tile;
    // splits inside one tile may still differ (I % F != 0). Both are
    // row-uniform, and both were refused before this change because the grid
    // does not divide the tile count.
    //
    // Written to discover rather than to pin. Solution indices, the
    // tile_fractions vector and select_reduction's thresholds are all library
    // details that a retune can move, so the case enumerates candidates,
    // resolves each one, and asserts on whichever lands in the new regime --
    // in both directions, since a candidate that resolves to parallel
    // reduction must still be refused.
    class RowUniformityClauseTwo_pre_checkin : public ::testing::Test
    {
    protected:
        void checkNewlyAdmittedSplit(const Problem& problem)
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";

            std::string libraryReason;
            if(!masterLibrary(libraryReason))
                GTEST_SKIP() << libraryReason;

            auto hardware = currentHardware();
            if(!hardware)
                GTEST_SKIP() << "could not describe the current device to TensileLite";

            RowUniformityHarness harness(problem);
            std::string          skipReason;
            if(!harness.setUp(skipReason))
            {
                if(skipReason.empty())
                    return;
                GTEST_SKIP() << skipReason;
            }

            const auto tensile = tensileProblemFor(problem, kWorkspaceBytes);

            int        enumeratedCount = 0;
            const auto candidates      = harness.candidateAlgos(enumeratedCount, 256);

                int         streamKCandidates   = 0;
                int         admitted            = 0;
                int         admittedParallel    = 0;
                int         refusedParallel     = 0;
                std::string firstAdmitted;

                for(const auto& candidate : candidates)
                {
                    std::string reason;
                    auto        solution = solutionForAlgo(candidate, reason);
                    if(!solution)
                        continue;

                    const StreamKResolution resolved
                        = resolveStreamK(*solution, tensile, *hardware);
                    if(!resolved.streamK)
                        continue;
                    ++streamKCandidates;

                    const std::string name = harness.solutionName(candidate);

                    // Parallel reduction: admit when the shared helper would
                    // (F = grid/tiles >= 2 and grid % tiles == 0 under static
                    // two-tile packing). Otherwise still refuse.
                    if(resolved.staticPacking && !resolved.tree)
                    {
                        const bool admitParallel
                            = resolved.tiles != 0 && resolved.grid % resolved.tiles == 0
                              && (resolved.grid / resolved.tiles) >= 2;
                        if(admitParallel)
                        {
                            EXPECT_EQ(harness.run(candidate, /*uniformMode=*/true),
                                      HIPBLAS_STATUS_SUCCESS)
                                << name
                                << " resolves to row-uniform parallel reduction and must be "
                                   "honored";
                            EXPECT_EQ(harness.firstNonUniformRowOfLastRun(), -1)
                                << name << " parallel launch must keep identical D rows";
                            ++admittedParallel;
                            continue;
                        }

                        EXPECT_EQ(harness.run(candidate, /*uniformMode=*/true),
                                  HIPBLAS_STATUS_INVALID_VALUE)
                            << name
                            << " resolves to parallel reduction that is not row-uniform and "
                               "must still be refused";
                        ++refusedParallel;
                        continue;
                    }

                    if(!resolved.newlyAdmitted)
                        continue;

                    // The split is only one of the gate's clauses. Consulting the
                    // selection-time predicate for the rest -- it now resolves
                    // StreamK / GSU / StaggerU the same way solve() does -- is
                    // what makes the success assertion below an assertion about
                    // a launch-legal winner, not a kernel the gate would still
                    // refuse.
                    if(!solution->uniformSummationOrderSupported(tensile, *hardware))
                        continue;

                    // Pin the resolution, not just the outcome: asserting only
                    // success would let a future threshold change degrade this case
                    // into a duplicate of the pre-existing one with no signal.
                    //
                    // Clause 2 is grid = F * tiles with F >= 2 and skTiles == tiles.
                    // That admits two K-splits:
                    //   even: extraIters == 0 and I % skItersPerWG == 0 (F divides I)
                    //   leftover: extraIters != 0, admitted only when the kernel
                    //     redistributes extras within each tile. Intra-tile chunk
                    //     lengths may still differ when I % F != 0; that is the
                    //     leftover regime, not the even-split one.
                    EXPECT_EQ(resolved.grid % resolved.tiles, 0u)
                        << name << ": clause 2 requires the grid to be a multiple of the tile count";
                    EXPECT_NE(resolved.grid, resolved.tiles)
                        << name << ": a grid equal to the tile count is the pre-existing regime";
                    EXPECT_EQ(resolved.split.args.skTiles, resolved.tiles);
                    EXPECT_NE(resolved.split.args.itersPerWG, resolved.itersPerTile);
                    ASSERT_NE(resolved.split.args.itersPerWG, 0u);

                    const bool leftoverSplit = resolved.split.extraIters != 0u;
                    if(leftoverSplit)
                    {
                        EXPECT_TRUE(resolved.perTileExtraIters)
                            << name << ": leftover extraIters=" << resolved.split.extraIters
                            << " (itersPerTile%skItersPerWG="
                            << (resolved.itersPerTile % resolved.split.args.itersPerWG)
                            << ") is admitted only with per-tile extra-iters; do not "
                               "classify it as the even K-split";
                    }
                    else
                    {
                        EXPECT_EQ(resolved.split.extraIters, 0u);
                        EXPECT_EQ(resolved.itersPerTile % resolved.split.args.itersPerWG, 0u);
                    }

                    if(admitted == 0)
                    {
                        firstAdmitted = name;
                        RecordProperty("tiles", static_cast<int>(resolved.tiles));
                        RecordProperty("iters_per_tile", static_cast<int>(resolved.itersPerTile));
                        RecordProperty("sk_grid", static_cast<int>(resolved.grid));
                        RecordProperty("grid_over_tiles",
                                       static_cast<int>(resolved.grid / resolved.tiles));
                        RecordProperty("sk_tiles", static_cast<int>(resolved.split.args.skTiles));
                        RecordProperty("sk_iters_per_wg",
                                       static_cast<int>(resolved.split.args.itersPerWG));
                        RecordProperty("extra_iters",
                                       static_cast<int>(resolved.split.extraIters));
                        RecordProperty("leftover_split", leftoverSplit ? 1 : 0);
                    }
                    ++admitted;

                    EXPECT_EQ(harness.run(candidate, /*uniformMode=*/true), HIPBLAS_STATUS_SUCCESS)
                        << name << " has a row-uniform StreamK split (tiles=" << resolved.tiles
                        << " itersPerTile=" << resolved.itersPerTile << " grid=" << resolved.grid
                        << " skTiles=" << resolved.split.args.skTiles
                        << " skItersPerWG=" << resolved.split.args.itersPerWG
                        << " extraIters=" << resolved.split.extraIters
                        << (leftoverSplit ? ", leftover per-tile extra-iters" : ", even K-split")
                        << ") and must be admitted rather than refused";

                    const int64_t badRow = harness.firstNonUniformRowOfLastRun();
                    EXPECT_EQ(badRow, -1)
                        << "Row " << badRow << " of D differs bitwise from row 0 for " << name;
                }

                RecordProperty("arch", gpuArchName());
                RecordProperty("algos_enumerated", enumeratedCount);
                RecordProperty("candidates_tried", static_cast<int>(candidates.size()));
                RecordProperty("streamk_candidates", streamKCandidates);
                RecordProperty("newly_admitted", admitted);
                RecordProperty("admitted_parallel", admittedParallel);
                RecordProperty("refused_parallel", refusedParallel);

                if(admitted == 0 && admittedParallel == 0 && refusedParallel == 0)
                {
                    const std::string arch      = gpuArchName();
                    const std::string processor = arch.substr(0, arch.find(':'));
                    const std::string detail
                        = std::string("No candidate resolved into either the newly admitted "
                                      "StreamK split regime, an admitted parallel reduction, or "
                                      "a refused parallel reduction, so this run witnessed "
                                      "neither. arch=")
                          + arch + " problem=" + std::to_string(problem.m) + "x"
                          + std::to_string(problem.n) + "x" + std::to_string(problem.k)
                          + " smCountTarget=" + std::to_string(problem.smCountTarget)
                          + " useBias=" + (problem.useBias ? "1" : "0")
                          + " algos_enumerated=" + std::to_string(enumeratedCount)
                          + " candidates_tried=" + std::to_string(candidates.size())
                          + " streamk_candidates=" + std::to_string(streamKCandidates);
                    // No Stream-K kernels in this device library for this
                    // problem: skip rather than fail-closed. Math CI gfx942 and
                    // TheRock gfx94X enumerate algos but streamk_candidates==0
                    // even with Bias; the GridBased exact-size SK entry from
                    // report 09 is not in those libraries.
                    if(streamKCandidates == 0)
                        GTEST_SKIP() << detail;
                    // Fail-closed only when Stream-K candidates exist and still
                    // none of the ClauseTwo outcomes fired (gate/steering bug):
                    //   gfx950 + no-bias  (Math CI / local MI355X)
                    //   gfx942 + Bias     (only if this library actually has SK)
                    // Elsewhere skip: gfx1201 and other empty-SK arches are
                    // already covered by streamKCandidates==0 above.
                    const bool expectWitness
                        = (processor.rfind("gfx950", 0) == 0 && !problem.useBias)
                          || (processor.rfind("gfx942", 0) == 0 && problem.useBias);
                    if(expectWitness)
                        FAIL() << detail;
                    GTEST_SKIP() << detail;
                }

                RecordProperty("first_admitted_solution", firstAdmitted);
            }
        };

    // An 80-CU budget through the public HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET
    // attribute. This is the configuration report 09 identified as reaching
    // the new regime on a stock MI300X, where the tuned entry is a bf16-in /
    // f32-out exact-size match.
    TEST_F(RowUniformityClauseTwo_pre_checkin, SplitRegime_4096x32x10240_SmCount80)
    {
        checkNewlyAdmittedSplit({4096, 32, 10240, HIP_R_16BF, 80});
    }

    // The same shape with the budget left unset, so the grid selector sees
    // every CU. Which candidates land in which regime changes completely, and
    // both directions must still hold.
    TEST_F(RowUniformityClauseTwo_pre_checkin, SplitRegime_4096x32x10240_AllCUs)
    {
        checkNewlyAdmittedSplit({4096, 32, 10240, HIP_R_16BF, 0});
    }

    // Bias epilogue of the same shape. Libraries that ship a Stream-K Bias
    // kernel (some GridBased gfx942 packs) still fail-closed when candidates
    // exist but none resolve. Math CI gfx942 / TheRock gfx94X ship zero
    // Stream-K solutions here, so checkNewlyAdmittedSplit skips instead.
    TEST_F(RowUniformityClauseTwo_pre_checkin, SplitRegime_4096x32x10240_SmCount80_Bias)
    {
        Problem problem{4096, 32, 10240, HIP_R_16BF, 80, /*useBias=*/true};
        checkNewlyAdmittedSplit(problem);
    }

    // Same Bias shape with the full CU count: on a stock MI300X (~304 CU) the
    // resolution flips to parallel and must still be refused under uniform summation order.
    TEST_F(RowUniformityClauseTwo_pre_checkin, SplitRegime_4096x32x10240_AllCUs_Bias)
    {
        Problem problem{4096, 32, 10240, HIP_R_16BF, 0, /*useBias=*/true};
        checkNewlyAdmittedSplit(problem);
    }

    // =======================================================================
    // Uniform-summation-order Stream-K grid steering (parallel admission + mixed-split snap)
    //
    // Host-only: synthesised SK3 solution + gfx950 analytical HipAMDGPU, same
    // pattern as tensilelite CuCount_test (which CI does not build).
    // =======================================================================

    TensileLite::hip::HipAMDGPU uniformitySteeringDevice()
    {
        using arch_t = origami::hardware_t::architecture_t;
        auto hw      = std::make_shared<origami::hardware_t>(
            arch_t::gfx950,
            /*N_CU=*/256,
            /*L2=*/163840,
            /*rf_capacity=*/262144,
            /*NUM_XCD=*/8,
            1.0,
            1.0,
            1.0,
            4000000,
            1.2,
            1,
            std::make_tuple(0.0, 0.008, 0.0));

        TensileLite::hip::HipAMDGPU device;
        device.processor          = TensileLite::AMDGPU::Processor::gfx950;
        device.computeUnitCount   = 256;
        device.deviceName         = "row_uniformity_grid_steering";
        device.analyticalHardware = hw;
        device.persistentDynamicGrid
            = static_cast<int>(origami::grid_selection_t::k_split_aware);
        device.persistentFixedGrid      = 0;
        device.persistentMaxCUs         = 0;
        device.persistentGridMultiplier = 1;
        return device;
    }

    std::shared_ptr<TensileLite::ContractionSolution> uniformitySteeringSolution()
    {
        auto solution = probeSolution();
        solution->sizeMapping.depthU                = 64;
        solution->sizeMapping.matrixInstruction     = {16, 16, 32, 1};
        solution->sizeMapping.CUOccupancy           = 1;
        solution->sizeMapping.workspaceSizePerElemC = 4;
        solution->internalArgsSupport.perTileExtraIters = false;
        return solution;
    }

    TensileLite::ContractionProblemGemm uniformityGemm(size_t m, size_t n, size_t k)
    {
        auto problem = TensileLite::ContractionProblemGemm::GEMM(
            false, false, m, n, k, m, n, m, 1.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setWorkspaceSize(32ull << 20);
        return problem;
    }

    TEST(RowUniformityGridSteering_pre_checkin, KeepParallelUnderUniformSummationOrderWhenEligible)
    {
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        auto problem  = uniformityGemm(512, 512, 8192);
        const size_t tiles = problem.getNumTiles(solution->sizeMapping, 1);

        problem.setParams().setUniformSummationOrder(0);
        EXPECT_EQ(solution->getSKReduction(problem, device), origami::reduction_t::parallel);

        problem.setParams().setUniformSummationOrder(1);
        EXPECT_EQ(solution->getSKReduction(problem, device), origami::reduction_t::parallel)
            << "uniform summation order must keep parallel when SK3 static, non-atomic, and obstacles clear";

        const size_t grid
            = solution->getSKGrid(problem, device, tiles, origami::reduction_t::parallel);
        EXPECT_TRUE(TensileLite::StreamK::isParallelReductionRowUniform(
            origami::reduction_t::parallel,
            grid,
            solution->sizeMapping.streamKAtomic,
            /*staticTwoTilePacking=*/true,
            tiles))
            << "gate helper must admit the resolved parallel settings (grid=" << grid
            << " tiles=" << tiles << ")";
        // Empirical note: report 15 measured UNIFORM for this parallel-window
        // class (512x512x8192) under mode-off; mode-on now keeps that reduction
        // when the admission helper holds, so the bitwise row guarantee rides
        // the same tile-symmetric PartialIdx mapping.
    }

    TEST(RowUniformityGridSteering_pre_checkin, ForceTreeUnderUniformSummationOrderWhenIneligible)
    {
        auto solution = uniformitySteeringSolution();
        solution->sizeMapping.streamKAtomic = 1;
        auto device  = uniformitySteeringDevice();
        auto problem = uniformityGemm(512, 512, 8192);

        problem.setParams().setUniformSummationOrder(0);
        EXPECT_EQ(solution->getSKReduction(problem, device), origami::reduction_t::parallel);

        problem.setParams().setUniformSummationOrder(1);
        EXPECT_EQ(solution->getSKReduction(problem, device), origami::reduction_t::tree)
            << "uniform summation order must force tree when parallel is ineligible (StreamKAtomic=1)";
    }

    TEST(RowUniformityGridSteering_pre_checkin, ForceTreeUnderUniformSummationOrderCustomKernel)
    {
        auto solution = uniformitySteeringSolution();
        solution->customKernel.name      = "DummyCustomKernel";
        solution->customKernel.generated = false;
        auto device  = uniformitySteeringDevice();
        auto problem = uniformityGemm(512, 512, 8192);

        problem.setParams().setUniformSummationOrder(0);
        EXPECT_EQ(solution->getSKReduction(problem, device), origami::reduction_t::tree);
        problem.setParams().setUniformSummationOrder(1);
        EXPECT_EQ(solution->getSKReduction(problem, device), origami::reduction_t::tree);
    }

    // A grid below the tile count keeps its size under uniform summation order
    // and runs all data-parallel (skTiles == 0), so every workgroup still loops
    // over several whole tiles instead of the launch widening to one tile each.
    TEST(RowUniformityGridSteering_pre_checkin, NonDivisorGridBelowTilesRunsAllDataParallel)
    {
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        device.persistentDynamicGrid = 0;
        device.persistentFixedGrid   = 10;

        auto         problem = uniformityGemm(512, 512, 1024);
        const size_t tiles   = problem.getNumTiles(solution->sizeMapping, 1);
        ASSERT_EQ(tiles, 16u);

        problem.setParams().setUniformSummationOrder(0);
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree), 10u);
        EXPECT_FALSE(solution->streamKUniformOrderDataParallel(problem, device, tiles, 10, nullptr));

        problem.setParams().setUniformSummationOrder(1);
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree), 10u);
        EXPECT_TRUE(solution->streamKUniformOrderDataParallel(problem, device, tiles, 10, nullptr));
    }

    TEST(RowUniformityGridSteering_pre_checkin, DivisorGridBelowTilesRunsAllDataParallel)
    {
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        device.persistentDynamicGrid = 0;
        device.persistentFixedGrid   = 8;

        auto         problem = uniformityGemm(512, 512, 1024);
        const size_t tiles   = problem.getNumTiles(solution->sizeMapping, 1);
        ASSERT_EQ(tiles, 16u);

        problem.setParams().setUniformSummationOrder(1);
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree), 8u)
            << "g0 | T, g0 < T keeps g0 and drops the StreamK section";
        EXPECT_TRUE(solution->streamKUniformOrderDataParallel(problem, device, tiles, 8, nullptr))
            << "the mixed GridDividesTiles split must not be packed";
    }

    TEST(RowUniformityGridSteering_pre_checkin, AllPartialNonDivisorFRequiresCapability)
    {
        // T=4, I=17 (K=1088, DepthU=64), g0=8=T*F with F=2 and 2 does not divide 17.
        // Without perTileExtraIters: snap to T. With capability: keep T*F.
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        device.persistentDynamicGrid = 0;
        device.persistentFixedGrid   = 8;

        auto         problem = uniformityGemm(256, 256, 1088);
        const size_t tiles   = problem.getNumTiles(solution->sizeMapping, 1);
        const size_t I
            = std::max(size_t{1}, problem.getItersPerTile(solution->sizeMapping));
        ASSERT_EQ(tiles, 4u);
        ASSERT_EQ(I, 17u);
        // The whole point of the case: F=2 must NOT divide I, otherwise the
        // capability bit is not what decides the outcome.
        ASSERT_EQ(I % 2, 1u);

        // Mode off: fixed grid unchanged.
        problem.setParams().setUniformSummationOrder(0);
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree), 8u);

        problem.setParams().setUniformSummationOrder(1);
        solution->internalArgsSupport.perTileExtraIters = false;
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree), tiles)
            << "Without perTileExtraIters, F that does not divide I must snap down to T";

        solution->internalArgsSupport.perTileExtraIters = true;
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree), 8u)
            << "With perTileExtraIters, F need not divide I; keep T*F when workspace fits";
    }

    TEST(RowUniformityGridSteering_pre_checkin, ParallelSnapSkipsFIRequirement)
    {
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        device.persistentDynamicGrid = 0;
        device.persistentFixedGrid   = 8;

        auto         problem = uniformityGemm(256, 256, 1088);
        const size_t tiles   = problem.getNumTiles(solution->sizeMapping, 1);
        const size_t I
            = std::max(size_t{1}, problem.getItersPerTile(solution->sizeMapping));
        ASSERT_EQ(tiles, 4u);
        ASSERT_EQ(I, 17u);
        ASSERT_EQ(I % 2, 1u);

        problem.setParams().setUniformSummationOrder(1);
        solution->internalArgsSupport.perTileExtraIters = false;
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree), tiles)
            << "Tree without perTileExtraIters must still require F | I";
        EXPECT_EQ(
            solution->getSKGrid(problem, device, tiles, origami::reduction_t::parallel), 8u)
            << "Parallel snap must skip F | I and keep T*F when workspace fits";
    }

    TEST(RowUniformityGridSteering_pre_checkin, ModeOffLeavesNaturalGridAndReduction)
    {
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        device.persistentFixedGrid      = 0;
        device.persistentMaxCUs         = 0;
        device.persistentGridMultiplier = 1;

        auto         problem = uniformityGemm(512, 512, 8192);
        const size_t tiles   = problem.getNumTiles(solution->sizeMapping, 1);

        problem.setParams().setUniformSummationOrder(0);
        EXPECT_EQ(problem.getParams().uniformSummationOrder(), 0);

        const auto   redOff  = solution->getSKReduction(problem, device);
        const size_t gridOff = solution->getSKGrid(problem, device, tiles, redOff);

        // Flag stays false (default): a second call must land on the same
        // reduction AND the same grid, i.e. the steering is inert when off.
        EXPECT_EQ(solution->getSKReduction(problem, device), redOff);
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, redOff), gridOff);

        // Confirm the off path above was actually parallel so the comparison is
        // meaningful. USO-on admits parallel for this eligible shape.
        EXPECT_EQ(redOff, origami::reduction_t::parallel);
    }

    // =======================================================================
    // Uniform summation order OFF + Stream-K tile scheduling ON.
    //
    // Both attributes default OFF and are independent: streamK5EffectiveDynamic()
    // picks the SK5 sub-mode from streamKTileSchedulingMode()
    // (HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT, bench flag
    // --streamk_tile_scheduling), not from uniform summation order. With both off the
    // dynamic-queue path is never reached, so a default bench sweep reports "no change"
    // and validates nothing here.
    //
    // Pinned: on the dynamic-queue path the workspace holds only the partials of
    // split tiles, so a launch that splits no tile needs none and never takes the
    // workspace-DP fallback (reduction = tree, grid = tiles). The per-XCD queue
    // counters live at the base of AddressFlags, not AddressWS, so charging for
    // them makes a workspace that exactly meets requiredWorkspaceSize() look short
    // and inflates the launch grid to the full tile count -- measured at up to 7.8x
    // on 62 of 207 Stream-K problems with uniform summation order never enabled.
    //
    // The test allocates EXACTLY requiredWorkspaceSize() and pins grid and tile count
    // as distinct literals, so any reintroduced term surfaces as the tile count. A
    // workspace one byte short of the static grid rule's partialTileSize(grid) must
    // keep the grid too, or that rule is back on the dynamic path.
    //
    // solve() is the instrument because resolveStreamKSettings() is private and
    // computeStreamKDecisions() mirrors the threshold independently and never carried
    // the queue term, so a test against that snapshot passes on a regressed build.
    TEST(RowUniformityGridSteering_pre_checkin, TileSchedulingOnModeOffPinsBaselineLaunchGrid)
    {
        auto solution = uniformitySteeringSolution();
        // SK5 hybrid: the only mode whose sub-mode streamK5EffectiveDynamic()
        // resolves, and therefore the only one tile scheduling can steer.
        solution->sizeMapping.tileProcessingStrategy = TensileLite::TileProcessingStrategy::StreamK;
        solution->sizeMapping.workAssignment = TensileLite::StreamK::WorkAssignment::Hybrid;

        auto device = uniformitySteeringDevice();
        // No override knobs: the grid must come from the CU-bounded analytical
        // selection, which is what "baseline" means here.
        device.persistentFixedGrid      = 0;
        device.persistentMaxCUs         = 0;
        device.persistentGridMultiplier = 1;

        auto problem = uniformityGemm(9984, 2048, 128);
        // Tile scheduling ON -- the attribute independent of uniform summation order.
        problem.setParams().setStreamKTileSchedulingMode(1);

        // Anti-vacuity: if this starts out true the test measures the mode-on path.
        problem.setParams().setUniformSummationOrder(0);
        ASSERT_EQ(problem.getParams().uniformSummationOrder(), 0)
            << "this test is only meaningful with uniform summation order OFF";
        ASSERT_TRUE(solution->streamK5EffectiveDynamic(problem, device))
            << "tile scheduling ON must resolve SK5 to the dynamic-queue sub-mode; "
               "otherwise the regressed code path is never reached";

        const size_t tiles = problem.getNumTiles(solution->sizeMapping, 1);
        // Dynamic queue forces tree reduction (resolveStreamKSettings), so the
        // grid query must use the same reduction the launch will use.
        const size_t selectedGrid
            = solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree);

        // Pinned, not derived. Baseline values for this shape on the synthetic
        // 256-CU / 8-XCD gfx950 device, from before the per-tile split mapping.
        ASSERT_EQ(tiles, 1248u);
        ASSERT_EQ(selectedGrid, 256u);
        // The grid leaves partial tiles, so the static grid rule would reserve
        // partialTileSize(grid) here. Without this the case below is vacuous.
        ASSERT_NE(tiles % selectedGrid, 0u);

        // Every work item is a whole tile, which writes no partial. Allocate EXACTLY
        // what the library asks for -- the allocation a phantom workspace term turns
        // into a fallback.
        const size_t requested = solution->requiredWorkspaceSize(problem, device);
        ASSERT_EQ(requested, 0u) << "a launch that splits no tile must reserve no partials";
        problem.setWorkspaceSize(requested);

        // Dummy addresses: solve() only stores pointers into the kernel argument
        // block, it never dereferences them.
        void* const                   fake = reinterpret_cast<void*>(0x1000);
        TensileLite::ContractionInputs inputs;
        inputs.a             = fake;
        inputs.b             = fake;
        inputs.c             = fake;
        inputs.d             = fake;
        inputs.ws            = fake;
        inputs.Synchronizer  = fake;
        inputs.alpha         = static_cast<float>(1);
        inputs.beta          = static_cast<float>(1);
        inputs.workspaceSize = requested;

        auto invocations = solution->solve(problem, inputs, device);
        ASSERT_FALSE(invocations.empty());
        const auto& main = invocations.front();

        // numWorkGroups.x IS sk.grid on a linear Stream-K launch (generateSingleCall
        // assigns it directly) and is the value packed into the SKGrid kernel argument.
        EXPECT_EQ(main.numWorkGroups.x, selectedGrid)
            << "launch grid must stay the CU-bounded persistent grid; " << tiles
            << " means the workspace-DP fallback fired on a workspace that exactly "
               "meets requiredWorkspaceSize() -- see the comment above this test";
        EXPECT_EQ(main.numWorkGroups.x, 256u);
        EXPECT_NE(main.numWorkGroups.x, tiles);
        EXPECT_EQ(main.numWorkGroups.y, 1u);
        EXPECT_EQ(main.numWorkGroups.z, 1u);

        // Work-item extents: what HipSolutionAdapter.cpp hands to hipExtModuleLaunchKernel.
        ASSERT_EQ(main.workGroupSize.x, 256u);
        EXPECT_EQ(main.numWorkItems.x, 256u * 256u);
        EXPECT_EQ(main.numWorkItems.y, main.workGroupSize.y);
        EXPECT_EQ(main.numWorkItems.z, main.workGroupSize.z);

        // Short of the static grid rule's partials, the dynamic launch must still
        // keep its grid: it has no partials for that workspace to fall short of.
        const size_t gridRuleBytes = solution->partialTileSize(selectedGrid);
        ASSERT_GT(gridRuleBytes, 0u);
        problem.setWorkspaceSize(gridRuleBytes - 1);
        inputs.workspaceSize = gridRuleBytes - 1;
        auto belowGridRule   = solution->solve(problem, inputs, device);
        ASSERT_FALSE(belowGridRule.empty());
        EXPECT_EQ(belowGridRule.front().numWorkGroups.x, selectedGrid)
            << "a workspace that holds every partial the launch writes must not take "
               "the DP fallback";
    }

    // MinItersPerCU (ContractionSolution.cpp, mirrors origami::streamk) is the
    // floor on iterations per Stream-K workgroup that the F-star search
    // enforces via `if((I / F) < MinItersPerCU) continue;`. Every other case
    // here sits at or above the floor, so lowering the constant would go
    // unnoticed. Bracket it from both sides with parallel reduction, which
    // skips the F | I requirement and therefore isolates this one condition:
    //   I=16, F=2 -> I/F == 8 must be ACCEPTED (fails if the floor rises to 9)
    //   I=15, F=2 -> I/F == 7 must be REJECTED (fails if the floor drops to 7)
    TEST(RowUniformityGridSteering_pre_checkin, MinItersPerCUBoundaryIsEight)
    {
        auto device          = uniformitySteeringDevice();
        device.persistentDynamicGrid = 0;
        device.persistentFixedGrid   = 8; // g0 = 8 = T * 2 with T = 4

        // K=1024, DepthU=64 -> I = 16, so I / F = 8 sits exactly on the floor.
        {
            auto         solution = uniformitySteeringSolution();
            auto         problem  = uniformityGemm(256, 256, 1024);
            const size_t tiles    = problem.getNumTiles(solution->sizeMapping, 1);
            const size_t I
                = std::max(size_t{1}, problem.getItersPerTile(solution->sizeMapping));
            ASSERT_EQ(tiles, 4u);
            ASSERT_EQ(I, 16u);
            ASSERT_EQ(I / 2, 8u);

            problem.setParams().setUniformSummationOrder(1);
            EXPECT_EQ(
                solution->getSKGrid(problem, device, tiles, origami::reduction_t::parallel), 8u)
                << "I/F == MinItersPerCU (8) is admissible; F=2 must be kept";
        }

        // K=960, DepthU=64 -> I = 15, so I / F = 7 is one below the floor.
        {
            auto         solution = uniformitySteeringSolution();
            auto         problem  = uniformityGemm(256, 256, 960);
            const size_t tiles    = problem.getNumTiles(solution->sizeMapping, 1);
            const size_t I
                = std::max(size_t{1}, problem.getItersPerTile(solution->sizeMapping));
            ASSERT_EQ(tiles, 4u);
            ASSERT_EQ(I, 15u);
            ASSERT_EQ(I / 2, 7u);

            problem.setParams().setUniformSummationOrder(1);
            EXPECT_EQ(
                solution->getSKGrid(problem, device, tiles, origami::reduction_t::parallel), tiles)
                << "I/F == 7 is below MinItersPerCU (8); F=2 must be refused and "
                   "the grid must snap down to all-full (T)";
        }
    }

    // StreamKFlagElements bounds the grid of any launch that takes the flag
    // protocol. The F-star search carries that bound as one of its
    // admissibility conditions, so the grid it selects already satisfies it.
    //
    // The three tests below pin the three regimes:
    //   * the bound binds and a smaller uniform grid exists -- take it
    //   * the bound binds and no uniform grid at or below it exists -- fall
    //     back to all-full, which is exempt because it has no partial tiles
    //   * the launch never reaches the flags -- the bound must not constrain it
    //
    // Selecting under the bound and clamping after it are not the same thing:
    // clamping rewrites tiles*F to StreamKFlagElements, which is not in general
    // a multiple of the tile count, and the resulting ragged split is then
    // refused outright (kSplitCases/FlagClampedGridNotRowUniform).

    TEST(RowUniformityGridSteering_pre_checkin, FlagRegionBoundBindsInsideTheSnap)
    {
        // T=100 (1280x1280, MT 128x128), I=256 (K=16384, DepthU=64),
        // g0 = 3200 = T*32. F=32 and F=16 both divide I and both clear
        // MinItersPerCU, so the flag bound is the only thing separating them.
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        device.persistentDynamicGrid = 0;
        device.persistentFixedGrid   = 3200;

        auto problem = uniformityGemm(1280, 1280, 16384);
        // Large enough that partialTileSize() never rejects a candidate here;
        // the bound, not the workspace, has to be what decides.
        problem.setWorkspaceSize(1ull << 30);

        const size_t tiles = problem.getNumTiles(solution->sizeMapping, 1);
        const size_t I
            = std::max(size_t{1}, problem.getItersPerTile(solution->sizeMapping));
        ASSERT_EQ(tiles, 100u);
        ASSERT_EQ(I, 256u);
        ASSERT_EQ(I % 32, 0u) << "F=32 must be rejected by the flag bound alone";
        ASSERT_GT(3200u, static_cast<size_t>(TensileLite::StreamKFlagElements));
        ASSERT_LE(solution->partialTileSize(3200), problem.workspaceSize());

        // With the mode off the F-star search never runs, so nothing narrows g0
        // to a uniform grid. The post-selection clamp is untouched and still has
        // the last write, and it fires on exactly this shape (g0 exceeds the
        // region and tiles % g0 != 0), so the launch is handed the bound itself.
        // 2048 is not a multiple of the tile count -- it is the ragged split the
        // clamped case at the end of this test re-derives, and the shape
        // selecting under the bound exists to avoid.
        problem.setParams().setUniformSummationOrder(0);
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree),
                  static_cast<size_t>(TensileLite::StreamKFlagElements))
            << "mode off: no snap, so the fixed grid is cut back only by the "
               "post-selection flag clamp";

        problem.setParams().setUniformSummationOrder(1);
        const size_t grid
            = solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree);
        EXPECT_EQ(grid, 1600u)
            << "F must step down to the largest value keeping T*F inside the flag region";
        EXPECT_LE(grid, static_cast<size_t>(TensileLite::StreamKFlagElements));
        EXPECT_EQ(grid % tiles, 0u) << "the selected grid must stay a multiple of the tiles";

        // The grid is admissible on its own terms, not merely small enough.
        const TensileLite::StreamK::Static::Split split
            = TensileLite::StreamK::Static::computeSplit(
                tiles, I, grid, /*skFullTiles=*/1, /*forceDPOnly=*/false);
        EXPECT_TRUE(
            TensileLite::StreamK::Static::isRowUniform(split,
                                                       tiles,
                                                       I,
                                                       grid,
                                                       solution->internalArgsSupport.perTileExtraIters,
                                                       problem.getParams().uniformSummationOrder()))
            << "grid=" << grid << " must pack row-uniformly";

        // What clamping after selection produces instead -- the mode-off grid above.
        const TensileLite::StreamK::Static::Split clamped
            = TensileLite::StreamK::Static::computeSplit(
                tiles, I, TensileLite::StreamKFlagElements, 1, false);
        EXPECT_FALSE(TensileLite::StreamK::Static::isRowUniform(
            clamped,
            tiles,
            I,
            TensileLite::StreamKFlagElements,
            solution->internalArgsSupport.perTileExtraIters,
            problem.getParams().uniformSummationOrder()))
            << "the clamped grid is not row-uniform; selecting under the bound is what "
               "keeps this shape admissible";
    }

    // The bound cannot always be met by a grid that splits tiles, because the
    // tile count itself can exceed it. That is not a fail-closed case: F=1
    // leaves tiles % grid == 0, so there are no partial tiles and no flag
    // protocol, and the grid is legal at any size. The all-full grid is
    // therefore always available as the floor of the search.
    TEST(RowUniformityGridSteering_pre_checkin, AllFullGridExemptFromFlagRegionBound)
    {
        // T=4096 (8192x8192, MT 128x128) is already twice the bound.
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        device.persistentDynamicGrid = 0;
        device.persistentFixedGrid   = 8192; // g0 = T*2

        auto problem = uniformityGemm(8192, 8192, 1024);
        problem.setWorkspaceSize(1ull << 30);

        const size_t tiles = problem.getNumTiles(solution->sizeMapping, 1);
        const size_t I
            = std::max(size_t{1}, problem.getItersPerTile(solution->sizeMapping));
        ASSERT_EQ(tiles, 4096u);
        ASSERT_EQ(I, 16u);
        ASSERT_GT(tiles, static_cast<size_t>(TensileLite::StreamKFlagElements))
            << "the point of the case: no grid that splits tiles can fit the bound";
        ASSERT_EQ(I % 2, 0u);
        ASSERT_GE(I / 2, 8u);
        ASSERT_LE(solution->partialTileSize(8192), problem.workspaceSize())
            << "F=2 must be rejected by the flag bound, not by the workspace";

        problem.setParams().setUniformSummationOrder(1);
        const size_t grid
            = solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree);
        EXPECT_EQ(grid, tiles)
            << "with every F >= 2 outside the flag region, the search must land on all-full";
        EXPECT_EQ(tiles % grid, 0u)
            << "all-full leaves no partial tiles, so the launch takes no flag region and the "
               "bound does not apply -- the grid may legally exceed it";

        const TensileLite::StreamK::Static::Split split
            = TensileLite::StreamK::Static::computeSplit(
                tiles, I, grid, /*skFullTiles=*/1, /*forceDPOnly=*/false);
        EXPECT_TRUE(
            TensileLite::StreamK::Static::isRowUniform(split,
                                                       tiles,
                                                       I,
                                                       grid,
                                                       solution->internalArgsSupport.perTileExtraIters,
                                                       problem.getParams().uniformSummationOrder()))
            << "the all-full grid must remain admissible above the bound";
    }

    // Parallel reduction is passed Flags == nullptr and skips the flag protocol,
    // so it is one of the cases the clamp deliberately leaves alone. The search
    // is conditioned on the same predicates and must leave it alone too;
    // otherwise the bound would shrink grids that have no flag region to overrun.
    TEST(RowUniformityGridSteering_pre_checkin, FlagRegionBoundDoesNotBindParallelReduction)
    {
        auto solution = uniformitySteeringSolution();
        auto device   = uniformitySteeringDevice();
        device.persistentDynamicGrid = 0;
        device.persistentFixedGrid   = 3200;

        auto problem = uniformityGemm(1280, 1280, 16384);
        problem.setWorkspaceSize(1ull << 30);

        const size_t tiles = problem.getNumTiles(solution->sizeMapping, 1);
        ASSERT_EQ(tiles, 100u);
        ASSERT_GT(3200u, static_cast<size_t>(TensileLite::StreamKFlagElements));

        problem.setParams().setUniformSummationOrder(1);
        EXPECT_EQ(solution->getSKGrid(problem, device, tiles, origami::reduction_t::tree),
                  1600u)
            << "tree takes the flag region, so the bound binds";
        EXPECT_EQ(
            solution->getSKGrid(problem, device, tiles, origami::reduction_t::parallel), 3200u)
            << "parallel never reaches the flags; the bound must not shrink its grid";
    }

    // =======================================================================
    // Clustered Stream-K (PLAV2) on the host.
    //
    // The SplitRegime hardware cases above are the only other coverage of the
    // clustered path, and they skip on every CI lane without gfx1250 PLAV2
    // kernels. These cases build a clustered solution on a mock gfx1250 so the
    // block-level schedule resolveStreamK() reports is checked everywhere.
    //
    // The schedule depends on the CU count: the SplitRegime failures showed
    // up on 96-CU gfx1250 parts and not on 256-CU ones. Every cluster shape is
    // therefore resolved at both counts. On 96 CUs the shapes that failed
    // there (1x4, 2x4, 4x4) leave fewer clusters than blocks and fall back to
    // whole blocks, while on 256 CUs they split K.
    //
    // resolveStreamK() reads its clustered fields from
    // resolvePersistentSettings(), so comparing the two would be circular.
    // Instead each case checks the prediction against facts that do not come
    // from that call: the spatial block count worked out from the cluster
    // shape, the regime the case is meant to sit in, and the library's own
    // admission gate, uniformSummationOrderSupported().
    //
    // Not covered: the parallel-to-tree switch in
    // resolveClusteredStreamKSettings(). getSKReduction() returns parallel only
    // under k_split_aware grid selection, which needs analytical (origami)
    // hardware. probeHardware() forces persistentDynamicGrid = 0, so every
    // launch here starts, and stays, on tree reduction.
    // =======================================================================

    struct ClusterCase
    {
        const char*       name;
        int               computeUnits;
        TensileLite::dim3 clusterDim;
        // divideUp(32, clusterDim.x) * divideUp(1, clusterDim.y): with the
        // probe's 128x128 macro tile, 4096x32 is 32x1 tiles, all along M.
        size_t blocks;
        // True when K is split across workers; false when the schedule falls
        // back to one worker per block.
        bool splits;
    };

    void PrintTo(const ClusterCase& c, std::ostream* os)
    {
        *os << "{name=" << c.name << " computeUnits=" << c.computeUnits
            << " clusterDim=" << c.clusterDim.x << "x" << c.clusterDim.y << " blocks=" << c.blocks
            << " splits=" << c.splits << "}";
    }

    const ClusterCase kClusterCases[] = {
        // 256 CUs (as on d05-4): every shape splits K.
        // 1x4 spans N, where there is one tile, so blocks equal tiles; it pins
        // a shape that failed but cannot tell blocks from tiles on its own.
        {"Cus256_Cluster1x4", 256, TensileLite::dim3(1, 4, 1), 32, true},
        {"Cus256_Cluster2x4", 256, TensileLite::dim3(2, 4, 1), 16, true},
        {"Cus256_Cluster4x4", 256, TensileLite::dim3(4, 4, 1), 8, true},
        // Clusters along M, where the 32 tiles are, so blocks != tiles.
        {"Cus256_Cluster2x1", 256, TensileLite::dim3(2, 1, 1), 16, true},
        {"Cus256_Cluster4x1", 256, TensileLite::dim3(4, 1, 1), 8, true},

        // 96 CUs (as on f19-14). The shapes that failed there leave fewer
        // clusters than blocks (96/4 = 24 < 32, 96/8 = 12 < 16, 96/16 = 6 < 8),
        // so the schedule keeps every block whole.
        {"Cus96_Cluster1x4", 96, TensileLite::dim3(1, 4, 1), 32, false},
        {"Cus96_Cluster2x4", 96, TensileLite::dim3(2, 4, 1), 16, false},
        {"Cus96_Cluster4x4", 96, TensileLite::dim3(4, 4, 1), 8, false},
        // Narrow clusters still leave two clusters per block.
        {"Cus96_Cluster2x1", 96, TensileLite::dim3(2, 1, 1), 16, true},
        {"Cus96_Cluster4x1", 96, TensileLite::dim3(4, 1, 1), 8, true},
    };

    // The probe solution turned into a PLAV2 one: ABI2 persistent loop
    // arguments with a spatial cluster, as PersistentArgumentLayout_test.cpp
    // builds them.
    std::shared_ptr<TensileLite::ContractionSolution>
        probeClusterSolution(const TensileLite::dim3& clusterDim)
    {
        auto solution                                           = probeSolution();
        solution->sizeMapping.clusterDim                        = clusterDim;
        solution->sizeMapping.workspaceSizePerElemC             = 4;
        solution->internalArgsSupport.version                   = 3;
        solution->internalArgsSupport.persistentLoopArgsVersion = 2;
        return solution;
    }

    // The SplitRegime_4096x32x10240 shape.
    TensileLite::ContractionProblemGemm probeClusterProblem(size_t workspaceBytes)
    {
        auto problem = TensileLite::ContractionProblemGemm::GEMM(
            false, false, 4096, 32, 10240, 4096, 10240, 4096, 0.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setParams().setUniformSummationOrder(1);
        problem.setWorkspaceSize(workspaceBytes);
        return problem;
    }

    class RowUniformityPLAV2Host_pre_checkin : public ::testing::TestWithParam<ClusterCase>
    {
    };

    // With unlimited workspace the CU count alone decides the regime: a real
    // K-split over spatial blocks (the regime the gate newly admits, and the
    // one #16413 fixed), or whole blocks when there are fewer clusters than
    // blocks.
    TEST_P(RowUniformityPLAV2Host_pre_checkin, ResolvesRegimeAndMatchesGate)
    {
        const ClusterCase& c = GetParam();
        const auto hardware  = probeHardware(TensileLite::AMDGPU::Processor::gfx1250, c.computeUnits);
        const auto solution  = probeClusterSolution(c.clusterDim);
        const auto problem   = probeClusterProblem(std::numeric_limits<size_t>::max());

        ASSERT_TRUE(solution->usesStreamKSpatialCluster());
        ASSERT_EQ(problem.getNumTiles(solution->sizeMapping, 1), 32u);

        const auto launch   = solution->resolvePersistentSettings(problem, hardware);
        const auto resolved = resolveStreamK(*solution, problem, hardware);

        // Spatial blocks, not tiles, are what the clustered schedule splits.
        EXPECT_EQ(resolved.tiles, c.blocks);

        // Pin the regime so the case cannot quietly drift into another one.
        EXPECT_EQ(launch.reduction, origami::reduction_t::tree)
            << "the mock cannot reach parallel reduction; see the section comment";
        EXPECT_EQ(launch.clusterSchedule.wholeBlocksOnly, !c.splits)
            << "fallbackReason=" << launch.clusterSchedule.fallbackReason;
        EXPECT_EQ(resolved.newlyAdmitted, c.splits)
            << "blocks=" << resolved.tiles << " grid=" << resolved.grid
            << " skTiles=" << resolved.split.args.skTiles;
        if(!c.splits)
        {
            EXPECT_LT(resolved.grid, c.blocks) << "fewer clusters than blocks";
            EXPECT_EQ(resolved.split.args.skTiles, 0u);
        }
        EXPECT_TRUE(resolved.rowUniform);

        // Consistency check only: under uniform summation order the gate
        // admits every case here. The block counts and regime checks above
        // are what catch a wrong prediction.
        EXPECT_EQ(resolved.rowUniform, solution->uniformSummationOrderSupported(problem, hardware));
    }

    // A workspace too small for the partials leaves every block whole. Where
    // the schedule would have split K, that is
    // wholeBlocks("insufficient-workspace"): the grid drops to the block count
    // and the split empties. Where it already kept blocks whole, the workspace
    // is never consulted. Either way nothing is newly admitted.
    TEST_P(RowUniformityPLAV2Host_pre_checkin, InsufficientWorkspaceKeepsBlocksWhole)
    {
        const ClusterCase& c = GetParam();
        const auto hardware  = probeHardware(TensileLite::AMDGPU::Processor::gfx1250, c.computeUnits);
        const auto solution  = probeClusterSolution(c.clusterDim);
        const auto problem   = probeClusterProblem(1);

        ASSERT_TRUE(solution->usesStreamKSpatialCluster());

        const auto launch   = solution->resolvePersistentSettings(problem, hardware);
        const auto resolved = resolveStreamK(*solution, problem, hardware);

        ASSERT_TRUE(launch.clusterSchedule.wholeBlocksOnly);
        if(c.splits)
        {
            EXPECT_EQ(launch.clusterSchedule.fallbackReason, "insufficient-workspace");
            EXPECT_EQ(resolved.grid, c.blocks);
        }

        EXPECT_EQ(resolved.tiles, c.blocks);
        EXPECT_LE(resolved.grid, c.blocks);
        EXPECT_EQ(resolved.split.args.skTiles, 0u);
        EXPECT_FALSE(resolved.newlyAdmitted);
        EXPECT_EQ(resolved.rowUniform, solution->uniformSummationOrderSupported(problem, hardware));
    }

    INSTANTIATE_TEST_SUITE_P(RowUniformity,
                             RowUniformityPLAV2Host_pre_checkin,
                             ::testing::ValuesIn(kClusterCases),
                             [](const ::testing::TestParamInfo<ClusterCase>& info) {
                                 return std::string(info.param.name);
                             });

    // TensileCreateLibrary writes the UID map and MasterSolutionLibrary reads
    // it; only the file name, the directory and the meaning of an index tie
    // them together. Every entry would load every lazy .dat, so an even sample
    // of entries, including the first and the last, is checked.
    TEST(SolutionUidMapping_pre_checkin, InstalledMapResolvesEachUidToItsSolution)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        std::string reason;
        auto        library = masterLibrary(reason);
        if(!library)
            GTEST_SKIP() << reason;
        auto hardware = currentHardware();
        ASSERT_NE(hardware, nullptr);

        ASSERT_EQ(library->uidMappingStatus(), ContractionLibrary::UidMappingStatus::Loaded)
            << library->uidMappingPath;
        auto const& mapping = library->uidMapping();
        ASSERT_FALSE(mapping.empty());

        constexpr size_t samples  = 256;
        size_t const     stride   = std::max<size_t>(1, (mapping.size() - 1) / (samples - 1));
        size_t           checked  = 0;
        size_t           position = 0;
        for(auto const& [uid, index] : mapping)
        {
            if(position % stride == 0 || position + 1 == mapping.size())
            {
                auto solution = library->getSolutionByIndex(*hardware, index);
                ASSERT_NE(solution, nullptr) << "index " << index;
                EXPECT_EQ(solution->solutionUid, uid) << "index " << index;
                auto byUid = library->getSolutionByUid(*hardware, uid);
                ASSERT_NE(byUid, nullptr) << "uid " << uid;
                EXPECT_EQ(byUid->index, solution->index) << "uid " << uid;
                ++checked;
            }
            ++position;
        }
        EXPECT_GE(checked, std::min(samples, mapping.size()));

        uint64_t unknown = 1;
        while(mapping.count(unknown))
            ++unknown;
        EXPECT_EQ(library->getSolutionByUid(*hardware, unknown), nullptr);
    }

    // getUidFromAlgo reads the UID off the solution at the algo's index; the
    // map holds the UIDs TensileCreateLibrary wrote. A UID that maps back to
    // its algo's index is the stored one, not just a distinct non-zero value.
    TEST(SolutionUidMapping_pre_checkin, GetUidFromAlgoMapsBackToItsIndex)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        std::string reason;
        auto        library = masterLibrary(reason);
        if(!library)
            GTEST_SKIP() << reason;
        ASSERT_EQ(library->uidMappingStatus(), ContractionLibrary::UidMappingStatus::Loaded)
            << library->uidMappingPath;
        auto const& mapping = library->uidMapping();

        hipblasLtHandle_t handle;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        const hipDataType types[] = {HIP_R_32F, HIP_R_16F, HIP_R_16BF};
        size_t            checked = 0;
        for(auto type : types)
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> algos;
            if(hipblaslt_ext::getAllAlgos(handle,
                                          hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                          HIPBLAS_OP_N,
                                          HIPBLAS_OP_N,
                                          type,
                                          type,
                                          type,
                                          type,
                                          HIPBLAS_COMPUTE_32F,
                                          algos)
               != HIPBLAS_STATUS_SUCCESS)
            {
                ADD_FAILURE() << "getAllAlgos failed for data type " << type;
                continue;
            }

            for(auto& result : algos)
            {
                const int index = hipblaslt_ext::getIndexFromAlgo(result.algo);
                if(index < 0 || index >= TensileLite::JitKernelIndexBase)
                    continue;
                const uint64_t uid = hipblaslt_ext::getUidFromAlgo(handle, result.algo);
                auto           it  = mapping.find(uid);
                if(it == mapping.end())
                {
                    ADD_FAILURE() << "UID " << uid << " of solution index " << index
                                  << " is not in the UID map";
                    continue;
                }
                EXPECT_EQ(it->second, index) << "UID " << uid;
                ++checked;
            }
        }

        hipblasLtDestroy(handle);

        // The installed library and its UID map were found above, so a device
        // with no TensileLite algorithm to check is a failure, not a skip.
        EXPECT_GT(checked, 0u) << "No TensileLite algorithms available on this device";
    }

} // namespace
