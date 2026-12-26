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

#include <cmath>
#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/dtype.hpp"
#include "framework/intensity.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "reference/noise_salt_and_pepper_ref.hpp"

using namespace rpptest;

namespace {

// Identity, AllSalt and AllPepper are the corners with a golden; Mixed checks the per-pixel
// structure and the noise/salt rates; Seed checks reproducibility.
enum class Check { Identity, AllSalt, AllPepper, Mixed, Seed };

struct SaltAndPepperParams {
    Check check;
    std::string name() const {
        switch (check) {
            case Check::Identity:
                return "Identity";
            case Check::AllSalt:
                return "AllSalt";
            case Check::AllPepper:
                return "AllPepper";
            case Check::Mixed:
                return "Mixed";
            case Check::Seed:
                return "Seed";
        }
        return "UNK";
    }
};

// Away from 0 and 1 so a wrong [0,1] -> stored mapping shows, and exact under both rounding and
// truncation of v * 255.
constexpr float kSalt = 0.8f;
constexpr float kPepper = 0.2f;

// Per-image probabilities for Mixed, cycled over the batch so a kernel reading the wrong image's
// parameters lands outside the rate bound.
constexpr float kMixedNoise[] = {0.2f, 0.6f};
constexpr float kMixedSalt[] = {0.25f, 0.75f};

struct SnpArgs {
    float noise[2];
    float salt[2];
};

template <typename T>
class SaltAndPepperRun {
   public:
    explicit SaltAndPepperRun(const TestConfig& cfg)
        : cfg_(cfg),
          srcDesc(make_src_descriptor(cfg)),
          dstDesc(make_dst_descriptor(cfg)),
          roi(cfg.backend, cfg.size.n),
          input(element_count(srcDesc)) {
        const std::vector<RpptROI> roiVec = make_roi(srcDesc, cfg.roi);
        for (Rpp32u i = 0; i < cfg.size.n; ++i) roi[i] = roiVec[i];
        fill_input<T>(input.data(), input.size(), cfg.dtype);
    }

    // Returns the status: an ASSERT_* in a helper would only return from the helper.
    RppStatus run(const SnpArgs& args, Rpp32u seed, std::vector<T>& out) {
        const std::size_t bytes = byte_size(srcDesc, cfg_.dtype);
        PinnedArray<Rpp32f> noise(cfg_.backend, cfg_.size.n), saltProb(cfg_.backend, cfg_.size.n),
            salt(cfg_.backend, cfg_.size.n), pepper(cfg_.backend, cfg_.size.n);
        for (Rpp32u i = 0; i < cfg_.size.n; ++i) {
            noise[i] = args.noise[i % 2];
            saltProb[i] = args.salt[i % 2];
            salt[i] = kSalt;
            pepper[i] = kPepper;
        }
        DeviceTensor src(cfg_.backend, bytes), dst(cfg_.backend, bytes);
        src.write(input.data(), bytes);
        dst.write(input.data(), bytes);  // define outside-ROI dst to mirror the golden
        RppHandle handle(cfg_.backend, cfg_.size.n);
        const RppStatus status = rppt_salt_and_pepper_noise(
            src.ptr(), &srcDesc, dst.ptr(), &dstDesc, noise.data(), saltProb.data(), salt.data(),
            pepper.data(), seed, roi.data(), XYWH, handle.get(), cfg_.backend);
        if (status != RPP_SUCCESS) return status;
        handle.sync();
        out.resize(input.size());
        dst.read(out.data(), bytes);
        return status;
    }

    const TestConfig& cfg_;
    RpptDesc srcDesc, dstDesc;  // RPP takes a non-const ptr
    PinnedArray<RpptROI> roi;
    std::vector<T> input;
};

template <typename T>
void run_identity(const TestConfig& cfg) {
    SaltAndPepperRun<T> r(cfg);
    std::vector<T> golden = r.input, actual;
    for_each_roi_io(r.srcDesc, r.dstDesc, r.roi.data(), XYWH,
                    [&](Rpp32u, Rpp32u, Rpp32u, Rpp32u, std::size_t srcIdx, std::size_t dstIdx) {
                        golden[dstIdx] = r.input[srcIdx];
                    });
    ASSERT_EQ(r.run({{0.0f, 0.0f}, {0.5f, 0.5f}}, 42u, actual), RPP_SUCCESS);
    EXPECT_TRUE(compare_roi<T>(actual.data(), golden.data(), r.dstDesc, r.roi.data(), XYWH, 0.0));
}

// noiseProbability 1 makes every pixel noise. The draw r is in [0, 1), so saltProbability 1 gives
// salt everywhere; saltProbability 0 gives pepper except where r == 0 exactly (2^-23 per pixel,
// and fixed for the fixed seed).
template <typename T>
void run_all_noise(const TestConfig& cfg, bool salt) {
    SaltAndPepperRun<T> r(cfg);
    std::vector<T> golden = r.input, actual;
    salt_and_pepper_fill_reference<T>(r.dstDesc, golden.data(), cfg.dtype, r.roi.data(), XYWH,
                                      salt ? kSalt : kPepper);
    const float p = salt ? 1.0f : 0.0f;
    ASSERT_EQ(r.run({{1.0f, 1.0f}, {p, p}}, 42u, actual), RPP_SUCCESS);
    EXPECT_TRUE(compare_roi<T>(actual.data(), golden.data(), r.dstDesc, r.roi.data(), XYWH, 0.0));
}

// Every ROI pixel must be the source pixel, all-salt, or all-pepper, and per image the noise and
// salt rates must sit within 5 binomial standard deviations of the requested probabilities. A
// source pixel that already equals salt or pepper counts as unchanged, which biases the noise
// rate down by well under the bound for fill_input's pattern.
template <typename T>
void run_mixed(const TestConfig& cfg) {
    SaltAndPepperRun<T> r(cfg);
    std::vector<T> actual;
    ASSERT_EQ(
        r.run({{kMixedNoise[0], kMixedNoise[1]}, {kMixedSalt[0], kMixedSalt[1]}}, 42u, actual),
        RPP_SUCCESS);

    const double saltStored = to_double(from_double<T>(from_unit(kSalt, cfg.dtype)));
    const double pepperStored = to_double(from_double<T>(from_unit(kPepper, cfg.dtype)));
    const Rpp32u channels = r.srcDesc.c;
    std::vector<std::size_t> pixels(cfg.size.n), noisy(cfg.size.n), salted(cfg.size.n);
    std::size_t badPixels = 0;
    for_each_roi_pixel(
        r.srcDesc, r.dstDesc, r.roi.data(), XYWH,
        [&](Rpp32u n, Rpp32u, Rpp32u, std::size_t srcPix, std::size_t dstPix) {
            bool same = true, allSalt = true, allPepper = true;
            for (Rpp32u c = 0; c < channels; ++c) {
                const double out = to_double(actual[channel_index(r.dstDesc, dstPix, c)]);
                same &= out == to_double(r.input[channel_index(r.srcDesc, srcPix, c)]);
                allSalt &= out == saltStored;
                allPepper &= out == pepperStored;
            }
            ++pixels[n];
            if (same) return;
            if (allSalt || allPepper) {
                ++noisy[n];
                salted[n] += allSalt;
            } else {
                ++badPixels;
            }
        });
    EXPECT_EQ(badPixels, 0u) << "pixels that are neither the source, all-salt, nor all-pepper";

    auto within = [](std::size_t hits, std::size_t trials, double p) {
        if (trials == 0) return true;
        const double rate = static_cast<double>(hits) / trials;
        return std::fabs(rate - p) <= 5.0 * std::sqrt(p * (1.0 - p) / trials) + 0.01;
    };
    for (Rpp32u n = 0; n < cfg.size.n; ++n) {
        EXPECT_TRUE(within(noisy[n], pixels[n], kMixedNoise[n % 2]))
            << "image " << n << ": noise rate " << noisy[n] << "/" << pixels[n] << ", expected "
            << kMixedNoise[n % 2];
        EXPECT_TRUE(within(salted[n], noisy[n], kMixedSalt[n % 2]))
            << "image " << n << ": salt rate " << salted[n] << "/" << noisy[n] << ", expected "
            << kMixedSalt[n % 2];
    }
}

// Same seed must give bit-identical output; a different seed must differ.
template <typename T>
void run_seed(const TestConfig& cfg) {
    SaltAndPepperRun<T> r(cfg);
    const SnpArgs args{{0.5f, 0.5f}, {0.5f, 0.5f}};
    std::vector<T> seed42a, seed42b, seed1337;
    ASSERT_EQ(r.run(args, 42u, seed42a), RPP_SUCCESS);
    ASSERT_EQ(r.run(args, 42u, seed42b), RPP_SUCCESS);
    ASSERT_EQ(r.run(args, 1337u, seed1337), RPP_SUCCESS);

    EXPECT_TRUE(compare_roi<T>(seed42b.data(), seed42a.data(), r.dstDesc, r.roi.data(), XYWH, 0.0))
        << "same seed produced different output";
    EXPECT_FALSE(
        compare_roi<T>(seed1337.data(), seed42a.data(), r.dstDesc, r.roi.data(), XYWH, 0.0))
        << "different seeds produced bit-identical output";
}

std::vector<WithParams<SaltAndPepperParams>> salt_and_pepper_configs() {
    // Same-layout cases plus both directions of the fused output-layout conversion.
    const std::vector<TestConfig> grid = concat_configs({
        make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv, {Roi::Full, Roi::Partial},
                     {presets::kTailWidthSize}),
        make_configs(presets::kDefaultDTypes, presets::kLayoutsFull, {Roi::Full, Roi::Partial},
                     {presets::kDefaultSize, presets::kSubVectorSize}),
    });
    std::vector<WithParams<SaltAndPepperParams>> configs = with_params<SaltAndPepperParams>(
        grid, {SaltAndPepperParams{Check::Identity}, SaltAndPepperParams{Check::AllSalt},
               SaltAndPepperParams{Check::AllPepper}});
    // The rate bound needs enough pixels per image, so Mixed runs at the default size only.
    const std::vector<WithParams<SaltAndPepperParams>> mixed = with_params<SaltAndPepperParams>(
        make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv, {Roi::Full}),
        {SaltAndPepperParams{Check::Mixed}});
    const std::vector<WithParams<SaltAndPepperParams>> seed = with_params<SaltAndPepperParams>(
        make_configs({DType::U8}, {Layout::PKD3}, {Roi::Full}), {SaltAndPepperParams{Check::Seed}});
    configs.insert(configs.end(), mixed.begin(), mixed.end());
    configs.insert(configs.end(), seed.begin(), seed.end());
    return configs;
}

}  // namespace

// Full name:
// Image_Effects/SaltAndPepperNoiseTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Check>
class SaltAndPepperNoiseTest : public SkipListTest<WithParams<SaltAndPepperParams>> {};

TEST_P(SaltAndPepperNoiseTest, Correctness) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(p.cfg.dtype, [&](auto tag) {
        using T = Element<decltype(tag)>;
        switch (p.op.check) {
            case Check::Identity:
                run_identity<T>(p.cfg);
                break;
            case Check::AllSalt:
                run_all_noise<T>(p.cfg, true);
                break;
            case Check::AllPepper:
                run_all_noise<T>(p.cfg, false);
                break;
            case Check::Mixed:
                run_mixed<T>(p.cfg);
                break;
            case Check::Seed:
                run_seed<T>(p.cfg);
                break;
        }
    });
}

INSTANTIATE_TEST_SUITE_P(Image_Effects, SaltAndPepperNoiseTest,
                         ::testing::ValuesIn(salt_and_pepper_configs()),
                         op_config_name<SaltAndPepperParams>);
