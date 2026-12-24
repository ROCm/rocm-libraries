// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Origami Learned Correction (OLC) in TensileLite: the Stream-K launch OLC reads from Origami's
// context against the launch hipBLASLt takes, the switch, the dtype classes of logic files and
// problems, and the shipped models against the built library.

#include <Tensile/OrigamiOLC.hpp>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <origami/gemm_intermediates.hpp>
#include <origami/hardware.hpp>
#include <origami/nn/nn.hpp>
#include <origami/nn/olc/loaded_model.hpp>

#include <gtest/gtest.h>

#include "TestData.hpp"

#if defined(TENSILE_MSGPACK)
#include <Tensile/msgpack/MessagePack.hpp>
#include <msgpack.hpp>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    // Host-only gfx950 device (as StreamKLaunchSummary_test.cpp builds it): 256 CUs, 8 XCDs.
    TensileLite::hip::HipAMDGPU makeDevice()
    {
        using arch_t = origami::hardware_t::architecture_t;
        origami::hardware_t hw(arch_t::gfx950, 256, 163840, 262144, 8, 1.0, 1.0, 1.0, 4000000,
                               1.2, 1, std::make_tuple(0.0, 0.008, 0.0));
        TensileLite::hip::HipAMDGPU device;
        device.processor          = TensileLite::AMDGPU::Processor::gfx950;
        device.computeUnitCount   = 256;
        device.deviceName         = "test-gfx950";
        device.analyticalHardware = std::make_shared<origami::hardware_t>(hw);
        return device;
    }

    // A static (SK3) Stream-K solution, 128x128x64 macro tile.
    void makeStreamK(TensileLite::ContractionSolution& s, bool streamK = true)
    {
        auto& sm                  = s.sizeMapping;
        sm.tileProcessingStrategy = streamK ? TensileLite::TileProcessingStrategy::StreamK
                                            : TensileLite::TileProcessingStrategy::None;
        sm.workAssignment         = TensileLite::StreamK::WorkAssignment::StaticGrid;
        sm.streamKAtomic          = 0;
        sm.macroTile              = TensileLite::dim3(128, 128, 1);
        sm.workGroupSize          = TensileLite::dim3(256, 1, 1);
        sm.threadTile             = TensileLite::dim3(1, 1, 1);
        sm.depthU                 = 64;
        sm.matrixInstruction      = {16, 16, 32, 1};
        sm.CUOccupancy            = 2;
        sm.workspaceSizePerElemC  = 4;
    }

    TensileLite::ContractionProblemGemm makeProblem(size_t m, size_t n, size_t k)
    {
        auto p = TensileLite::ContractionProblemGemm::GEMM(false, false, m, n, k, m, n, m, 1.0,
                                                            false, 1);
        p.setComputeInputTypeA(rocisa::DataType::Float);
        p.setComputeInputTypeB(rocisa::DataType::Float);
        p.setWorkspaceSize(std::numeric_limits<size_t>::max());
        return p;
    }

} // namespace

// OLC reads the Stream-K launch from Origami's context (gemm_intermediates_t::launch): with the
// inputs the prediction row passes (the kernel's per-element workspace and per-tile-extras
// capability, the call's CU budget and uniform summation order), it is the launch
// computeStreamKDecisions takes.
TEST(OrigamiOLC, ContextLaunchIsTheDecision)
{
    namespace TL      = TensileLite;
    const auto device = makeDevice();
    const auto& hw    = *device.analyticalHardware;
    TL::ContractionSolution s;
    makeStreamK(s);
    int withPartials = 0, compared = 0;
    for(int uso : {0, 1})
        for(int perTile : {0, 1})
            for(int budget : {0, 224})
                for(auto [m, n, k] : std::vector<std::array<size_t, 3>>{{4096, 4224, 512},
                                                                       {1024, 1024, 8192},
                                                                       {512, 512, 16384},
                                                                       {2048, 1024, 4096},
                                                                       {1536, 1536, 2048},
                                                                       {768, 768, 12288},
                                                                       {3072, 3200, 1024},
                                                                       {256, 4096, 30000}})
                {
                    SCOPED_TRACE(std::to_string(m) + "x" + std::to_string(n) + "x"
                                 + std::to_string(k) + " uso " + std::to_string(uso) + " perTile "
                                 + std::to_string(perTile) + " budget " + std::to_string(budget));
                    s.internalArgsSupport.perTileExtraIters = perTile != 0;
                    auto p = TL::ContractionProblemGemm::GEMM(
                        false, false, m, n, k, m, n, m, 1.0, false, 1);
                    p.setComputeInputTypeA(rocisa::DataType::Float);
                    p.setComputeInputTypeB(rocisa::DataType::Float);
                    p.setWorkspaceSize(std::numeric_limits<size_t>::max());
                    p.setParams().setUniformSummationOrder(uso);
                    p.setParams().setSmCountTarget(budget);
                    const auto d = s.computeStreamKDecisions(p, device);

                    origami::problem_t op;
                    op.size                    = {m, n, k};
                    op.num_cus                 = static_cast<size_t>(budget);
                    op.uniform_summation_order = uso != 0;
                    origami::config_t c;
                    c.mt                        = {128, 128, 64};
                    c.mi                        = {16, 16, 32};
                    c.occupancy                 = 2;
                    c.workspace_size            = std::numeric_limits<size_t>::max();
                    c.workspace_size_per_elem_c = 4;
                    c.stream_k                  = 3;
                    origami::tensile_params_t tp;
                    tp.stream_k_per_tile_extra_iters = perTile != 0;
                    c.backend                        = tp;
                    const origami::gemm::context_t ctx(op, hw, c);
                    const auto L = origami::gemm::compute_context_launch(op, hw, c, ctx);
                    EXPECT_EQ(L.final_grid, d.grid());
                    EXPECT_EQ(L.tiles, d.tiles);
                    EXPECT_EQ(L.reduction, d.reduction);
                    EXPECT_EQ(L.sk_tiles, d.skTiles());
                    EXPECT_EQ(L.sk_split, d.skSplit());
                    EXPECT_EQ(L.is_dynamic, d.isDynamic);
                    EXPECT_EQ(L.iters_per_tile,
                              std::max<size_t>(1, p.getItersPerTile(s.sizeMapping)));
                    withPartials += origami::streamk::launch_partials(L).partials > 0;
                    ++compared;
                }
    EXPECT_EQ(compared, 64);
    EXPECT_GT(withPartials, 0);
}

// Off unless HIPBLASLT_ORIGAMI_OLC=1: deserialization loads no model (nn_models.olc stays
// invalid_handle) and findTopSolutions asks for no re-rank, so stock Origami ranking is untouched.
TEST(OrigamiOLC, OffByDefault)
{
    const char* v = std::getenv("HIPBLASLT_ORIGAMI_OLC");
    if(v != nullptr && std::string(v) == "1")
        GTEST_SKIP() << "HIPBLASLT_ORIGAMI_OLC=1 is set";
    EXPECT_FALSE(TensileLite::OrigamiOLC::enabled());
}

// The dtype class of a logic file (its index stems) and of a problem (the call).
TEST(OrigamiOLC, LogicAndProblemClasses)
{
    namespace OLC = TensileLite::OrigamiOLC;
    EXPECT_STREQ(
        OLC::logicClass("TensileLibrary_BB_BB_HA_Bias_SAV_UA_Type_BB_HPA_Contraction_l_Alik_"
                       "Bljk_Cijk_Dijk_ID75a0_gfx950"),
        "bf16");
    EXPECT_STREQ(OLC::logicClass("TensileLibrary_SS_SS_HA_Bias_SAV_UA_Type_SS_Contraction_l_Alik_"
                                "Bljk_Cijk_Dijk_ID75a0_gfx950"),
                 "tf32");
    EXPECT_STREQ(OLC::logicClass("TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_"
                                 "Alik_Bljk_Cijk_Dijk_ID75a0_gfx950"),
                 "fp16");
    EXPECT_EQ(OLC::logicClass("TensileLibrary_DD_DD_HA_Bias_SAV_UA_Type_DD_HPA_Contraction_l_"
                              "Alik_Bljk_Cijk_Dijk_ID75a0_gfx950"),
              nullptr);
    EXPECT_EQ(OLC::logicClass("TensileLiteLibrary_lazy_gfx950_Mapping"), nullptr);

    EXPECT_STREQ(OLC::logicClass("TensileLibrary_F8F8_BF8_HA_Bias_SAB_SAV_UA_Type_F8B_HPA_"
                                "Contraction_l_Ailk_Bjlk_Cijk_Dijk_ID75a0_gfx950"),
                 "fp8");

    auto p = makeProblem(512, 512, 512);
    EXPECT_EQ(OLC::problemClass(p), nullptr); // strict f32
    p.setF32XdlMathOp(rocisa::DataType::XFloat32);
    EXPECT_STREQ(OLC::problemClass(p), "tf32");

    // fp8 is plain F8BS: Float8 compute input, unset or scalar A/B scales, no alpha vector, MX
    // blocks or swizzled operands.
    using rocisa::DataType;
    auto f8 = [](DataType a, DataType b, DataType cd) {
        return TensileLite::ContractionProblemGemm::GEMM_Strides(
            false, false, a, b, cd, cd, 512, 512, 512, 1, 512, 512 * 512, 512, 512 * 512, 512,
            512 * 512, 512, 512 * 512, 0.0);
    };
    auto q = f8(DataType::Float8, DataType::Float8, DataType::BFloat16);
    EXPECT_STREQ(OLC::problemClass(q), "fp8");
    q.setUseScaleAB("Scalar");
    EXPECT_STREQ(OLC::problemClass(q), "fp8");
    EXPECT_STREQ(OLC::problemClass(f8(DataType::Half, DataType::Half, DataType::Half)), "fp16");
    q.setUseScaleAB("Vector");
    EXPECT_EQ(OLC::problemClass(q), nullptr);
    q.setUseScaleAB("");
    q.setMXScaleA(DataType::E8, 32);
    q.setMXScaleB(DataType::E8, 32);
    EXPECT_EQ(OLC::problemClass(q), nullptr);
    EXPECT_EQ(OLC::problemClass(f8(DataType::Float8, DataType::BFloat8, DataType::BFloat16)),
              nullptr);
    auto bf16Math = f8(DataType::Float8, DataType::Float8, DataType::BFloat16);
    bf16Math.setComputeInputTypeA(DataType::BFloat16);
    bf16Math.setComputeInputTypeB(DataType::BFloat16);
    EXPECT_EQ(OLC::problemClass(bf16Math), nullptr);
    auto alphaVec = f8(DataType::Float8, DataType::Float8, DataType::BFloat16);
    alphaVec.setUseScaleAlphaVec(1);
    EXPECT_EQ(OLC::problemClass(alphaVec), nullptr);
    auto swizzled = f8(DataType::Float8, DataType::Float8, DataType::BFloat16);
    swizzled.setSwizzleTensorA(true);
    EXPECT_EQ(OLC::problemClass(swizzled), nullptr);
    EXPECT_EQ(OLC::problemClass(f8(DataType::Float8, DataType::Float8, DataType::Float)), nullptr);
}

namespace
{
    namespace fs = std::filesystem;

    // The library root (holding <arch>/) to check: HIPBLASLT_ORIGAMI_OLC_TEST_LIBRARY, else
    // this build's, else the one installed with the tests (<prefix>/bin/hipblaslt-tensilelite/).
    fs::path builtLibraryRoot()
    {
        if(const char* env = std::getenv("HIPBLASLT_ORIGAMI_OLC_TEST_LIBRARY"))
            return env;
        std::vector<fs::path> dirs{TENSILELITE_TEST_BUILT_LIBRARY_DIR};
#ifdef __linux__
        std::error_code ec;
        const auto      exe = fs::read_symlink("/proc/self/exe", ec);
        if(!ec)
            dirs.push_back(exe.parent_path().parent_path().parent_path()
                           / TENSILELITE_TEST_INSTALLED_LIBRARY_DIR);
#endif
        for(auto const& dir : dirs)
            if(fs::is_directory(dir))
                return dir;
        return {};
    }

    bool hasKernelLibrary(fs::path const& archDir, std::string const& arch)
    {
        std::error_code ec;
        for(fs::directory_iterator it(archDir, ec), end; !ec && it != end; it.increment(ec))
        {
            const std::string name = it->path().filename().string();
            if(name.rfind("TensileLibrary_", 0) == 0 && name.find(arch) != std::string::npos)
                return true;
        }
        return false;
    }

    std::vector<fs::path> modelsIn(fs::path const& dir)
    {
        std::vector<fs::path> out;
        std::error_code       ec;
        for(fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
            if(it->path().extension() == ".orr")
                out.push_back(it->path());
        std::sort(out.begin(), out.end());
        return out;
    }

    std::string fileBytes(fs::path const& p)
    {
        std::ifstream f(p, std::ios::binary);
        return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    }
} // namespace

// A logic file's model: its index entry, else its base stem's (a CU/ID variant uses the base
// model), and a variant fine-tune <base model>_<variant>.orr next to the base model replaces it.
TEST(OrigamiOLC, ModelPathForLogic)
{
    namespace OLC = TensileLite::OrigamiOLC;
    const std::string stem
        = "TensileLibrary_BB_BB_HA_Bias_SAV_UA_Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk";
    const std::string hh
        = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk";
    std::string base;
    EXPECT_EQ(OLC::logicVariant(stem + "_gfx1250", &base), "");
    EXPECT_EQ(base, stem + "_gfx1250");
    EXPECT_EQ(OLC::logicVariant(stem + "_CU96_gfx1250", &base), "CU96");
    EXPECT_EQ(base, stem + "_gfx1250");
    EXPECT_EQ(OLC::logicVariant(stem + "_CU256_ID75a0_gfx950", &base), "CU256_ID75a0");
    EXPECT_EQ(base, stem + "_gfx950");
    EXPECT_EQ(OLC::logicVariant("TensileLiteLibrary_lazy_gfx1250_Mapping"), "");

    const fs::path dir = fs::temp_directory_path()
                         / ("olc_model_path_" + std::to_string(std::chrono::steady_clock::now()
                                                                   .time_since_epoch()
                                                                   .count()));
    fs::create_directories(dir);
    {
        std::ofstream(dir / "origami_nn_index")
            << stem << "_gfx1250\tolc\torigami_olc_gfx1250_bf16.orr\n"
            << hh << "_gfx1250\tolc\torigami_olc_gfx1250_fp16.orr\n"
            << stem << "_CU192_gfx1250\tolc\torigami_olc_gfx1250_bf16_cu192x.orr\n";
        for(auto f : {"origami_olc_gfx1250_bf16.orr",
                      "origami_olc_gfx1250_fp16.orr",
                      "origami_olc_gfx1250_bf16_cu192x.orr"})
            std::ofstream(dir / f) << "x";
    }
    auto file = [&](std::string const& s, std::string* how = nullptr) {
        const std::string p = OLC::modelPathForLogic(s, dir.string(), how);
        return p.empty() ? p : fs::path(p).filename().string();
    };
    std::string how;
    // Base stems: the index entry, never a fine-tune.
    EXPECT_EQ(file(stem + "_gfx1250"), "origami_olc_gfx1250_bf16.orr");
    EXPECT_EQ(file(hh + "_gfx1250"), "origami_olc_gfx1250_fp16.orr");
    // Variants without a fine-tune use the base model.
    EXPECT_EQ(file(stem + "_CU96_gfx1250", &how), "origami_olc_gfx1250_bf16.orr");
    EXPECT_NE(how.find("base model"), std::string::npos) << how;
    EXPECT_EQ(file(hh + "_CU96_gfx1250"), "origami_olc_gfx1250_fp16.orr");
    // No base entry, no model.
    EXPECT_EQ(file("TensileLibrary_BB_BB_UA_Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_CU96_"
                   "gfx1250"),
              "");
    // A dropped-in fine-tune replaces the base model for that variant only.
    std::ofstream(dir / "origami_olc_gfx1250_bf16_cu96.orr") << "x";
    EXPECT_EQ(file(stem + "_CU96_gfx1250", &how), "origami_olc_gfx1250_bf16_cu96.orr");
    EXPECT_NE(how.find("fine-tune for CU96"), std::string::npos) << how;
    EXPECT_EQ(file(hh + "_CU96_gfx1250"), "origami_olc_gfx1250_fp16.orr");
    EXPECT_EQ(file(stem + "_gfx1250"), "origami_olc_gfx1250_bf16.orr");
    // An explicit index entry of a variant is its base model.
    EXPECT_EQ(file(stem + "_CU192_gfx1250"), "origami_olc_gfx1250_bf16_cu192x.orr");
    fs::remove_all(dir);
}

// The row below is built through the MessagePack reader.
#if defined(TENSILE_MSGPACK)
namespace
{
    // A BF16 prediction row built in memory (as PredictionLibrary_test.cpp builds its rows):
    // twelve kernels of distinct tiles, then a second entry named as kernel 0 and a kernel
    // whose predicate fails the test's problem (it does not take alpha on the device).
    struct OLCRow
    {
        static constexpr int kDistinct  = 12;
        static constexpr int kDuplicate = 12;
        static constexpr int kRejected  = 13;

        TensileLite::SolutionMap<TensileLite::ContractionSolution> solutions;
        TensileLite::ContractionProblemPredictionLibrary           lib;

        OLCRow()
        {
            struct Spec
            {
                size_t mtM, mtN, depthU;
                int    miM, miN, miK, occupancy;
                bool   streamK;
            };
            const Spec       specs[kDistinct] = {{256, 256, 64, 16, 16, 32, 1, true},
                                                 {256, 128, 64, 16, 16, 32, 1, true},
                                                 {128, 256, 64, 16, 16, 32, 1, true},
                                                 {128, 128, 64, 16, 16, 32, 2, true},
                                                 {256, 224, 64, 16, 16, 32, 1, false},
                                                 {192, 256, 64, 16, 16, 32, 1, false},
                                                 {128, 128, 128, 16, 16, 32, 1, false},
                                                 {64, 128, 128, 16, 16, 32, 2, true},
                                                 {256, 64, 128, 32, 32, 16, 2, true},
                                                 {128, 64, 64, 32, 32, 16, 2, false},
                                                 {64, 64, 256, 16, 16, 32, 2, false},
                                                 {32, 64, 256, 16, 16, 32, 2, true}};
            std::vector<int> table;
            for(int i = 0; i <= kRejected; ++i)
            {
                auto const& spec = specs[i < kDistinct ? i : 0];
                auto        s    = std::make_shared<TensileLite::ContractionSolution>();
                makeStreamK(*s, spec.streamK);
                s->index                          = i;
                s->solutionName                   = "olc-row-" + std::to_string(i % kDistinct);
                s->kernelName                     = s->solutionName;
                s->problemType.aType              = rocisa::DataType::BFloat16;
                s->problemType.bType              = rocisa::DataType::BFloat16;
                s->problemType.cType              = rocisa::DataType::BFloat16;
                s->problemType.dType              = rocisa::DataType::BFloat16;
                s->problemType.useScaleAlphaVec   = i == kRejected ? 1 : 5;
                s->sizeMapping.macroTile          = TensileLite::dim3(spec.mtM, spec.mtN, 1);
                s->sizeMapping.depthU             = spec.depthU;
                s->sizeMapping.matrixInstruction  = {spec.miM, spec.miN, spec.miK, 1};
                s->sizeMapping.CUOccupancy        = spec.occupancy;
                s->sizeMapping.NumLoadsCoalescedA = 1;
                s->sizeMapping.NumLoadsCoalescedB = 1;
                solutions.emplace(i, s);
                table.push_back(i);
            }
            TensileLite::LibraryIOContext<TensileLite::ContractionSolution> ctx{"", {}, &solutions};
            msgpack::sbuffer                                                buffer;
            msgpack::pack(buffer, std::map<std::string, std::vector<int>>{{"table", table}});
            auto handle = msgpack::unpack(buffer.data(), buffer.size());
            TensileLite::Serialization::MessagePackInput input(handle.get(), &ctx);
            input.input(lib);
            EXPECT_TRUE(input.error.empty());
        }

        static TensileLite::ContractionProblemGemm problem(size_t m, size_t n, size_t k)
        {
            using rocisa::DataType;
            auto p = TensileLite::ContractionProblemGemm::GEMM_Strides(false,
                                                                       false,
                                                                       DataType::BFloat16,
                                                                       DataType::BFloat16,
                                                                       DataType::BFloat16,
                                                                       DataType::BFloat16,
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
            p.setComputeInputTypeA(DataType::BFloat16);
            p.setComputeInputTypeB(DataType::BFloat16);
            p.setWorkspaceSize(std::numeric_limits<size_t>::max());
            p.setUseScaleAlphaVec(1);
            p.setParams().setDeviceScalarAlpha(true);
            return p;
        }
    };

    // Restores the per-call logger when the test leaves.
    struct CallLog
    {
        std::vector<std::string> lines;
        CallLog()
        {
            TensileLite::OrigamiOLC::setCallLogger(
                [this](std::string const& line) { lines.push_back(line); });
        }
        ~CallLog()
        {
            TensileLite::OrigamiOLC::setCallLogger({});
        }
    };
} // namespace

// findTopSolutions with a model on the row (what deserialization sets with
// HIPBLASLT_ORIGAMI_OLC=1): the model re-orders Origami's top candidates and the row returns
// the same solutions as without it, those that pass the predicates, each once. The model is
// Origami's small bf16 test model (shared/origami/tests/data/olc, copied into the test data
// directory), loaded with the stamps and library it was exported with; no device and no built
// kernel library are needed.
TEST(OrigamiOLCRow, FindTopSolutionsReRanksWithTheModel)
{
    namespace olc        = origami::nn::olc;
    const fs::path model = TestData::Instance().file("origami-olc/olc_model_bf16.orr");
    ASSERT_TRUE(fs::is_regular_file(model)) << "no Origami OLC test model at " << model;

    olc::status_t status;
    std::string   detail;
    const auto    m = olc::ensemble_t::load_file(model.string(), status, detail);
    ASSERT_NE(m, nullptr) << olc::to_string(status) << ": " << detail;
    const olc::build_identity_t identity{m->head_string("origami_commit"),
                                         m->head_string("origami_source_hash"),
                                         m->head_string("feature_schema_id"),
                                         m->head_string("feature_schema_hash")};
    const auto                  handle = origami::nn::load_olc_model(
        model.string(),
        olc::deployment_t{m->head_string("arch"), m->head_string("dtype"), &m->library_manifest()},
        identity,
        &status,
        &detail);
    ASSERT_GE(handle, 0) << olc::to_string(status) << ": " << detail;

    OLCRow     row;
    const auto device = makeDevice();
    ASSERT_EQ(row.lib.solution_list.size(), static_cast<std::size_t>(OLCRow::kRejected + 1));

    using Picks  = std::vector<std::shared_ptr<TensileLite::ContractionSolution>>;
    auto indices = [](Picks const& picks) {
        std::vector<int> v;
        for(auto const& s : picks)
            v.push_back(s->index);
        return v;
    };

    int reordered = 0;
    for(auto const& mnk : std::vector<std::array<size_t, 3>>{{4096, 4096, 4096},
                                                             {1024, 1024, 8192},
                                                             {8192, 1024, 2048},
                                                             {512, 4096, 4096},
                                                             {2048, 2048, 512},
                                                             {16384, 512, 1024}})
    {
        SCOPED_TRACE(testing::Message() << mnk[0] << "x" << mnk[1] << "x" << mnk[2]);
        const auto problem = OLCRow::problem(mnk[0], mnk[1], mnk[2]);
        ASSERT_STREQ(TensileLite::OrigamiOLC::problemClass(problem), "bf16");

        // Without a model: Origami's order of the solutions that pass the predicates.
        row.lib.olc_model = origami::nn::invalid_handle;
        row.lib.solution_name_ids.clear();
        CallLog          log;
        const auto       stock = indices(row.lib.findTopSolutions(problem, device, -1));
        std::vector<int> passing;
        for(int i = 0; i < OLCRow::kRejected; ++i)
            passing.push_back(i);
        EXPECT_TRUE(log.lines.empty());
        ASSERT_TRUE(
            std::is_permutation(stock.begin(), stock.end(), passing.begin(), passing.end()));

        // With the model, as deserialization attaches it.
        row.lib.olc_model         = handle;
        row.lib.solution_name_ids = TensileLite::OrigamiOLC::solutionNameIds(row.lib.solution_list);
        const auto all            = row.lib.findTopSolutions(problem, device, -1);
        ASSERT_EQ(log.lines.size(), 1u);
        ASSERT_EQ(log.lines[0].rfind("Origami OLC ok ", 0), 0u) << log.lines[0];
        const auto ranked = indices(all);
        EXPECT_TRUE(
            std::is_permutation(ranked.begin(), ranked.end(), passing.begin(), passing.end()));
        // The model's top-1 (the call log names it) is the row's first pick.
        const std::string picked = " -> " + all.front()->name() + " (Origami rank ";
        EXPECT_NE(log.lines[0].find(picked), std::string::npos) << log.lines[0];
        reordered += ranked != stock;

        // A shorter request is the head of the same order.
        const auto top = indices(row.lib.findTopSolutions(problem, device, 3));
        ASSERT_EQ(top.size(), 3u);
        EXPECT_TRUE(std::equal(top.begin(), top.end(), ranked.begin()));
    }
    EXPECT_GT(reordered, 0) << "the model kept Origami's order on every problem";
}
#endif // TENSILE_MSGPACK

// The logic files the library check and the manifest read are found in every format a build
// writes: .dat, .dat.zlib and, with HIPBLASLT_ENABLE_YAML, .yaml. A stem is listed once, the lazy
// master and other classes and architectures are left out. Only names are read here.
TEST(OrigamiOLCLibrary, LibraryFilesInEveryFormat)
{
    const fs::path  dir = fs::temp_directory_path() / "origami-olc-library-files-test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    ASSERT_TRUE(fs::create_directories(dir));
    const std::string bb = "TensileLibrary_BB_BB_HA_Bias_SAV_UA_Type_BB_HPA_Contraction_l_";
    for(auto const* name : {"Alik_Bljk_Cijk_Dijk_gfx950.yaml",
                            "Ailk_Bljk_Cijk_Dijk_gfx950.dat",
                            "Ailk_Bjlk_Cijk_Dijk_gfx950.dat.zlib",
                            "Alik_Bjlk_Cijk_Dijk_gfx950.dat",
                            "Alik_Bjlk_Cijk_Dijk_gfx950.yaml",
                            "Alik_Bljk_Cijk_Dijk_gfx1250.yaml",
                            "Alik_Bljk_Cijk_Dijk_gfx950.txt"})
        std::ofstream(dir / (bb + name)).put('\n');
    for(auto const* name : {"TensileLibrary_lazy_gfx950.yaml",
                            "TensileLibrary_SS_SS_HA_Bias_SAV_UA_Type_SS_HPA_Contraction_l_Alik_"
                            "Bljk_Cijk_Dijk_gfx950.yaml",
                            "origami_nn_index"})
        std::ofstream(dir / name).put('\n');

    std::vector<std::string> files;
    std::string              error;
    ASSERT_TRUE(TensileLite::OrigamiOLC::libraryFiles(dir.string(), "gfx950", "bf16", files, error))
        << error;
    EXPECT_EQ(files,
              (std::vector<std::string>{bb + "Ailk_Bjlk_Cijk_Dijk_gfx950.dat.zlib",
                                        bb + "Ailk_Bljk_Cijk_Dijk_gfx950.dat",
                                        bb + "Alik_Bjlk_Cijk_Dijk_gfx950.dat",
                                        bb + "Alik_Bljk_Cijk_Dijk_gfx950.yaml"}));

    EXPECT_FALSE(TensileLite::OrigamiOLC::libraryFiles(
        dir.string(), "gfx950", "no-such-class", files, error));
    fs::remove_all(dir, ec);
}

// Every shipped OLC model (shared/origami/data/nn/olc/<arch>/*.orr; installed tests:
// the copies next to the library) is loaded the way hipBLASLt loads it with
// HIPBLASLT_ORIGAMI_OLC=1 (OrigamiOLC::loadForLogic): this build's feature schema, and the
// manifest diff against the kernel library this build made. A library change the model was not
// trained for (RETRAIN-REQUIRED) is reported as a warning, as hipBLASLt then keeps Origami's
// order; a build with HIPBLASLT_OLC_LIBRARY_CHECK_STRICT fails here. A model that cannot be
// read, and a library-directory copy that is not the shipped file, always fail.
TEST(OrigamiOLCLibrary, ShippedModelsAcceptBuiltLibrary)
{
    namespace olc      = origami::nn::olc;
    const fs::path lib = builtLibraryRoot();
    if(lib.empty())
        GTEST_SKIP() << "no built kernel library (set HIPBLASLT_ORIGAMI_OLC_TEST_LIBRARY to a "
                        "library directory holding <arch>/)";
    const fs::path shipped     = ORIGAMI_OLC_SHIPPED_MODELS;
    const bool     fromSources = fs::is_directory(shipped);
    const fs::path modelRoot   = fromSources ? shipped : lib;

    int tested = 0;
    for(auto const& entry : fs::directory_iterator(modelRoot))
    {
        const std::string arch    = entry.path().filename().string();
        const fs::path    archDir = lib / arch;
        if(!entry.is_directory() || !hasKernelLibrary(archDir, arch))
            continue;
        for(auto const& model : modelsIn(entry.path()))
        {
            SCOPED_TRACE(model.string() + " against " + archDir.string());
            olc::status_t status;
            std::string  detail;
            auto         m = olc::ensemble_t::load_file(model.string(), status, detail);
            ASSERT_NE(m, nullptr) << olc::to_string(status) << ": " << detail;
            const std::string dtype = m->head_string("dtype");

            const auto                        t0 = std::chrono::steady_clock::now();
            std::vector<olc::manifest_entry_t> library;
            std::string                       error;
            if(!TensileLite::OrigamiOLC::libraryManifest(
                   archDir.string(), arch, dtype, library, error))
            {
                ADD_FAILURE() << error;
                continue;
            }
            const auto diff   = olc::diff_library(*m, library);
            const auto handle = origami::nn::load_olc_model(
                model.string(), olc::deployment_t{arch, dtype, &library}, &status, &detail);
            if(diff.decision == olc::library_decision_t::retrain_required || handle < 0)
            {
                std::ostringstream why;
                why << model.filename().string() << " does not fit the " << arch
                    << " kernel library: " << diff.summary();
                if(handle < 0)
                    why << "; refused (" << olc::to_string(status) << "): " << detail;
                why << ". With HIPBLASLT_ORIGAMI_OLC=1 hipBLASLt would refuse the model and keep "
                       "stock Origami ranking. Retrain the model on this library (OrigamiML, "
                       "outside this repository; see shared/origami/README.md, \"Shipped OLC "
                       "models\") or drop the kernels from the PredictionMatching rows.";
#ifdef ORIGAMI_OLC_LIBRARY_CHECK_STRICT
                ADD_FAILURE() << why.str();
#else
                std::cout << "[origami olc] warning: " << why.str() << std::endl;
#endif
            }
            const double ms
                = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                      .count();
            std::cout << "[origami olc] " << model.filename().string() << " on " << archDir
                      << ": " << diff.summary() << " (" << ms << " ms)" << std::endl;

            if(fromSources)
            {
                const fs::path copy = archDir / model.filename();
                EXPECT_TRUE(fs::is_regular_file(copy) && fileBytes(copy) == fileBytes(model))
                    << copy << " is missing or not the shipped model: rebuild "
                    << "origami-nn-colocate-" << arch;
            }
            ++tested;
        }
    }
    if(tested == 0)
        GTEST_SKIP() << "no shipped model has a kernel library for its arch in " << lib;
}
