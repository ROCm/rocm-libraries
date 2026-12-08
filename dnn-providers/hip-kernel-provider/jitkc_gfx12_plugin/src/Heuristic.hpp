#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace jitkc_plugin
{

struct BirSummary
{
    uint32_t opCount = 2000;
    uint32_t ldsBytes = 16384;
    uint32_t estVgpr = 96;
    uint32_t loopBarrierCount = 2;
    uint32_t estWavesPerSimd = 12;
    uint32_t estWgsPerCu = 3;
};

struct GemmCandidate
{
    int bm = 64;
    int bn = 64;
    int bk = 32;
    int wavesM = 2;
    int wavesN = 2;
    int stages = 1;
    int vec = 8;
    int swz = 1;
    int gm = 4;
    int epi = 1;
    int splitK = 1;
    std::string knobsJson;
    BirSummary bir;
};

// zero-training roofline + wave-quantization + BIR-liveness heuristic for gfx1201 (64 CUs).
inline double scoreGemmCandidate(int64_t M,
                                 int64_t N,
                                 int64_t K,
                                 int64_t batch,
                                 const GemmCandidate& c)
{
    const double tilesM = std::ceil(static_cast<double>(M) / c.bm);
    const double tilesN = std::ceil(static_cast<double>(N) / c.bn);
    const int sk = std::max(1, c.splitK);
    const double totalTiles = static_cast<double>(batch) * sk * tilesM * tilesN;
    constexpr double kNumCus = 64.0;

    const double wgsPerCu = static_cast<double>(std::max<uint32_t>(1u, c.bir.estWgsPerCu));
    const double wavesPerSimd = static_cast<double>(std::max<uint32_t>(1u, c.bir.estWavesPerSimd));
    const double qTiles = std::ceil(totalTiles / kNumCus) * kNumCus;
    const double rounds = qTiles / (kNumCus * (1.0 + 0.08 * (wgsPerCu - 1.0)));

    // RDNA4: 16 max waves/SIMD, saturates ~10 waves/SIMD
    const double occEff = std::min(1.0, std::pow(wavesPerSimd / 10.0, 0.30));

    const double kPerSlice = static_cast<double>(K) / sk;
    const double kIters = std::ceil(kPerSlice / c.bk);
    const double vecEff = (c.vec >= 8) ? 1.0 : 1.25;
    const double stageFactor
        = (c.stages == 1) ? 1.0 : ((kIters >= 32.0 && wavesPerSimd >= 10.0) ? 1.01 : 1.12);
    double gmFactor = 1.0;
    if(c.gm > 1 && totalTiles >= 64.0)
        gmFactor = 0.96;
    else if(c.gm > 1 && totalTiles < 16.0)
        gmFactor = 1.03;
    const double computeCost = (static_cast<double>(c.bm) * c.bn * kPerSlice) / (occEff * 64.0);
    const double memCost = 12.0 * (static_cast<double>(c.bm + c.bn) * kPerSlice) * vecEff;
    const double kLoopCost
        = kIters * (static_cast<double>(c.bir.loopBarrierCount) * 600.0 + c.bir.opCount * 0.25);
    const double splitKPenalty = (sk > 1) ? (1.18 + 0.03 * sk) : 1.0;
    const double vgprPenalty = (c.bir.estVgpr > 240) ? 1.35 : 1.0;

    return rounds * (computeCost + memCost + kLoopCost) * stageFactor * gmFactor * splitKPenalty
           * vgprPenalty;
}

inline const std::vector<GemmCandidate>& igemmCandidates()
{
    // BIR summaries calibrated via jitkc_bir_dump --analyze on gfx1201
    static const std::vector<GemmCandidate> cands = {
        {128, 256, 32, 2, 4, 1, 8, 1, 4, 1, 1,
         R"({"bm":128,"bn":256,"bk":32,"waves_m":2,"waves_n":4,"vec":8,"swz":1,"stages":1,"epi":1,"gm":4})",
         {3384, 24576, 135, 2, 10, 2}},
        {256, 128, 32, 4, 2, 1, 8, 1, 4, 1, 1,
         R"({"bm":256,"bn":128,"bk":32,"waves_m":4,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":1,"gm":4})",
         {3384, 24576, 135, 2, 10, 2}},
        {128, 128, 64, 4, 2, 1, 8, 1, 4, 1, 1,
         R"({"bm":128,"bn":128,"bk":64,"waves_m":4,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":1,"gm":4})",
         {2150, 32768, 115, 2, 12, 2}},
        {128, 128, 32, 4, 2, 1, 8, 1, 4, 1, 1,
         R"({"bm":128,"bn":128,"bk":32,"waves_m":4,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":1,"gm":4})",
         {1894, 18432, 111, 2, 12, 3}},
        {64, 64, 64, 2, 2, 1, 8, 1, 4, 1, 1,
         R"({"bm":64,"bn":64,"bk":64,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":1,"gm":4})",
         {1620, 16384, 91, 2, 16, 4}},
        {64, 64, 64, 2, 2, 1, 8, 0, 1, 1, 1,
         R"({"bm":64,"bn":64,"bk":64,"waves_m":2,"waves_n":2,"vec":8,"swz":0,"stages":1,"epi":1,"gm":1})",
         {1580, 16384, 91, 2, 16, 4}},
        {64, 64, 32, 2, 2, 1, 8, 1, 4, 1, 1,
         R"({"bm":64,"bn":64,"bk":32,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":1,"gm":4})",
         {1450, 8192, 85, 2, 16, 8}},
        {64, 64, 32, 2, 2, 2, 8, 1, 4, 1, 1,
         R"({"bm":64,"bn":64,"bk":32,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":2,"epi":1,"gm":4})",
         {1775, 16384, 91, 2, 16, 4}},
        {64, 64, 32, 2, 2, 2, 4, 0, 4, 1, 1,
         R"({"bm":64,"bn":64,"bk":32,"waves_m":2,"waves_n":2,"vec":4,"swz":0,"stages":2,"epi":1,"gm":4})",
         {1775, 16384, 91, 2, 16, 4}},
        {64, 64, 64, 2, 2, 1, 8, 1, 4, 0, 4,
         R"({"bm":64,"bn":64,"bk":64,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":0,"gm":4,"split_k":4})",
         {1620, 16384, 91, 2, 16, 4}},
        {64, 64, 64, 2, 2, 1, 8, 1, 4, 0, 8,
         R"({"bm":64,"bn":64,"bk":64,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":0,"gm":4,"split_k":8})",
         {1620, 16384, 91, 2, 16, 4}},
        {64, 64, 32, 2, 2, 1, 8, 1, 4, 0, 4,
         R"({"bm":64,"bn":64,"bk":32,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":0,"gm":4,"split_k":4})",
         {1450, 8192, 85, 2, 16, 8}},
        {64, 64, 16, 2, 2, 1, 4, 0, 4, 0, 1,
         R"({"bm":64,"bn":64,"bk":16,"waves_m":2,"waves_n":2,"vec":4,"swz":0,"stages":1,"epi":0,"gm":4})",
         {1120, 4096, 75, 2, 16, 8}},
    };
    return cands;
}

inline const std::vector<GemmCandidate>& wino43Candidates()
{
    static const std::vector<GemmCandidate> cands = {
        {256, 128, 32, 4, 2, 1, 8, 1, 4, 1, 1,
         R"({"bm":256,"bn":128,"bk":32,"waves_m":4,"waves_n":2,"vec":8,"swz":1,"stages":1,"gm":4})",
         {3100, 24576, 130, 2, 10, 2}},
        {128, 256, 32, 2, 4, 1, 8, 1, 4, 1, 1,
         R"({"bm":128,"bn":256,"bk":32,"waves_m":2,"waves_n":4,"vec":8,"swz":1,"stages":1,"gm":4})",
         {3100, 24576, 130, 2, 10, 2}},
        {128, 128, 32, 2, 4, 1, 8, 1, 4, 1, 1,
         R"({"bm":128,"bn":128,"bk":32,"waves_m":2,"waves_n":4,"vec":8,"swz":1,"stages":1,"gm":4})",
         {1800, 16384, 108, 2, 12, 4}},
        {64, 64, 64, 2, 2, 1, 8, 0, 4, 1, 1,
         R"({"bm":64,"bn":64,"bk":64,"waves_m":2,"waves_n":2,"vec":8,"swz":0,"stages":1,"gm":4})",
         {1450, 16384, 89, 2, 16, 4}},
        {64, 64, 64, 2, 2, 1, 8, 0, 1, 1, 1,
         R"({"bm":64,"bn":64,"bk":64,"waves_m":2,"waves_n":2,"vec":8,"swz":0,"stages":1,"gm":1})",
         {1420, 16384, 89, 2, 16, 4}},
        {64, 64, 32, 2, 2, 1, 8, 1, 4, 1, 1,
         R"({"bm":64,"bn":64,"bk":32,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":1,"gm":4})",
         {1250, 8192, 82, 2, 16, 8}},
    };
    return cands;
}

// Step down one notch when ELF .note reveals VGPR > 128 or private_segment_fixed_size > 0.
inline std::string stepDownGemmKnobs(const std::string& knobsJson, bool isWino)
{
    auto replace = [](std::string s, const std::string& from, const std::string& to) {
        auto pos = s.find(from);
        if(pos != std::string::npos)
            s.replace(pos, from.size(), to);
        return s;
    };
    if(knobsJson.find("\"stages\":2") != std::string::npos)
        return replace(knobsJson, "\"stages\":2", "\"stages\":1");
    if(knobsJson.find("\"bm\":256") != std::string::npos)
        return replace(knobsJson, "\"bm\":256", "\"bm\":128");
    if(knobsJson.find("\"bn\":256") != std::string::npos)
        return replace(knobsJson, "\"bn\":256", "\"bn\":128");
    if(knobsJson.find("\"bm\":128") != std::string::npos
       && knobsJson.find("\"bn\":128") != std::string::npos)
    {
        if(isWino)
            return R"({"bm":64,"bn":64,"bk":64,"waves_m":2,"waves_n":2,"vec":8,"swz":0,"stages":1,"gm":4})";
        return R"({"bm":64,"bn":64,"bk":64,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":1,"epi":1,"gm":4})";
    }
    if(knobsJson.find("\"bk\":64") != std::string::npos)
        return replace(knobsJson, "\"bk\":64", "\"bk\":32");
    return "";
}

} // namespace jitkc_plugin
