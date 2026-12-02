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

#include <string>
#include <vector>

#include "framework/audio_config_param.hpp"
#include "framework/audio_setup.hpp"
#include "framework/audio_signal.hpp"
#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "reference/to_decibels_ref.hpp"

using namespace rpptest;

namespace {

// A power signal: a squared signal, so non-negative and spread over several decades, scaled per
// sample so each sample has a different maximum.
template <typename Signal>
struct Power {
    Signal signal;
    Rpp32f operator()(Rpp32u n, Rpp32u t, Rpp32u c) const {
        const Rpp32f v = signal(n, t, c);
        return (0.5f + 0.75f * n) * v * v;
    }
};

// The 2D form is a mel spectrogram (NFT): kMelRows filters by one frame per kFrameStep samples.
constexpr Rpp32u kMelRows = 40;
constexpr Rpp32s kFrameStep = 256;

struct ToDecibelsParams {
    float cutOffDB;
    float multiplier;
    float referenceMagnitude;  // 0: each sample's maximum
    bool twoD;                 // a mel spectrogram instead of the signal
    std::string name() const {
        return "cut" + num_token(cutOffDB) + "_m" + num_token(multiplier) + "_ref" +
               num_token(referenceMagnitude) + (twoD ? "_2d" : "_1d");
    }
};

// Runs rppt_to_decibels on input and returns its output. dst starts as the sentinel.
std::vector<Rpp32f> rpp_to_decibels(const AudioConfig& cfg, const RppHandle& handle, RpptDesc desc,
                                    const std::vector<Rpp32f>& input,
                                    const std::vector<RpptImagePatch>& patches,
                                    const ToDecibelsParams& p) {
    const std::size_t bytes = audio_byte_size(desc);
    std::vector<Rpp32f> actual = make_audio_output(desc);

    PinnedArray<RpptImagePatch> srcDims(cfg.backend, patches.size());
    for (std::size_t i = 0; i < patches.size(); ++i) srcDims[i] = patches[i];

    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    src.write(input.data(), bytes);
    dst.write(actual.data(), bytes);

    const RppStatus status =
        rppt_to_decibels(src.ptr(), &desc, dst.ptr(), &desc, srcDims.data(), p.cutOffDB,
                         p.multiplier, p.referenceMagnitude, handle.get(), cfg.backend);
    EXPECT_EQ(status, RPP_SUCCESS);

    handle.sync();
    dst.read(actual.data(), bytes);
    return actual;
}

// HOST computes the ratio and log in float, so both the ratio's and the result's rounding show
// up. Padding is not checked: the HIP kernel stores whole vectors.
const Bound kBound{1e-5, 1e-6};

void run_to_decibels_1d(const AudioConfig& cfg, const ToDecibelsParams& p) {
    const std::vector<Rpp32s> lengths = audio_lengths(cfg.shape);
    RpptDesc desc = make_audio_descriptor(cfg);

    const std::vector<Rpp32f> input =
        make_audio_input(desc, lengths, Power<TailPeak<Noise>>{{Noise{}, lengths}});
    std::vector<Rpp32f> golden = make_audio_output(desc);
    to_decibels_reference(input.data(), golden.data(), desc, lengths, p.cutOffDB, p.multiplier,
                          p.referenceMagnitude);

    RppHandle handle(cfg.backend, desc.n);
    const std::vector<Rpp32f> actual =
        rpp_to_decibels(cfg, handle, desc, input, audio_patch_tensor(lengths), p);
    EXPECT_TRUE(compare_audio(actual.data(), golden.data(), desc, lengths, kBound));
}

// gain scales the whole input, so a louder call can leave larger partial maxima in the scratch.
// Each sample's peak is its last frame (column), so a max reduction must cover the tail.
void run_to_decibels_2d(const AudioConfig& cfg, const RppHandle& handle, const ToDecibelsParams& p,
                        Rpp32f gain = 1.0f) {
    const std::vector<Rpp32s> lengths = audio_lengths(cfg.shape);
    const Rpp32u n = static_cast<Rpp32u>(lengths.size());
    std::vector<AudioPlane> planes(n);
    std::vector<RpptImagePatch> patches(n);
    std::vector<Rpp32s> frames(n);
    for (Rpp32u i = 0; i < n; ++i) {
        frames[i] = lengths[i] / kFrameStep + 1;
        planes[i] = {kMelRows, static_cast<Rpp32u>(frames[i])};
        patches[i] = {planes[i].cols, planes[i].rows};  // width, height
    }
    RpptDesc desc = make_audio_plane_descriptor(planes, NFT);

    const Power<TailPeak<Noise>> power{{Noise{}, frames}};
    const std::vector<Rpp32f> input = make_audio_plane_input(
        desc, planes, [&](Rpp32u s, Rpp32u t, Rpp32u k) { return gain * power(s, t, k); });
    std::vector<Rpp32f> golden = make_audio_output(desc);
    to_decibels_reference(input.data(), golden.data(), desc, planes, p.cutOffDB, p.multiplier,
                          p.referenceMagnitude);

    const std::vector<Rpp32f> actual = rpp_to_decibels(cfg, handle, desc, input, patches, p);
    EXPECT_TRUE(compare_audio_plane(actual.data(), golden.data(), desc, planes, kBound));
}

}  // namespace

// Full name:
// Audio_Arithmetic/ToDecibelsTest.Correctness/<Backend>_F32toF32_1ch_<Shape>_<NxMaxLen>_<Params>
class ToDecibelsTest : public SkipListTest<AudioWithParams<ToDecibelsParams>> {};

TEST_P(ToDecibelsTest, Correctness) {
    const auto& p = GetParam();
    if (p.op.twoD) {
        RppHandle handle(p.cfg.backend, audio_lengths(p.cfg.shape).size());
        run_to_decibels_2d(p.cfg, handle, p.op);
    } else
        run_to_decibels_1d(p.cfg, p.op);
}

// Power dB against each sample's maximum, and amplitude dB against a fixed reference, on a signal
// and on a mel spectrogram (a separate path in both backends). Both cut-offs floor a few percent
// of the values. Mono only: the 1D form is a single channel.
INSTANTIATE_TEST_SUITE_P(Audio_Arithmetic, ToDecibelsTest,
                         ::testing::ValuesIn(audio_with_params<ToDecibelsParams>(
                             make_audio_configs({1}), {{-30.0f, 10.0f, 0.0f, false},
                                                       {-40.0f, 20.0f, 2.0f, false},
                                                       {-30.0f, 10.0f, 0.0f, true},
                                                       {-40.0f, 20.0f, 2.0f, true}})),
                         audio_op_config_name<ToDecibelsParams>);

// Full name:
// Audio_Arithmetic/ToDecibelsReusedHandleTest.Correctness/<Backend>_F32toF32_1ch_Ragged_*
class ToDecibelsReusedHandleTest : public SkipListTest<AudioConfig> {};

// A loud uniform mel batch, then a ragged one through the same handle. Both share one grid, so
// blocks wholly outside the narrower ragged samples line up with scratch the loud call filled;
// each sample's reference must still be the maximum of its own plane.
TEST_P(ToDecibelsReusedHandleTest, Correctness) {
    const AudioConfig& cfg = GetParam();
    const ToDecibelsParams p{-30.0f, 10.0f, 0.0f, true};
    RppHandle handle(cfg.backend, audio_lengths(cfg.shape).size());
    run_to_decibels_2d({cfg.backend, cfg.channels, AudioShape::Uniform}, handle, p, 1000.0f);
    run_to_decibels_2d(cfg, handle, p);
}

INSTANTIATE_TEST_SUITE_P(Audio_Arithmetic, ToDecibelsReusedHandleTest,
                         ::testing::ValuesIn(make_audio_configs({1}, {AudioShape::Ragged})),
                         audio_config_param_name);
