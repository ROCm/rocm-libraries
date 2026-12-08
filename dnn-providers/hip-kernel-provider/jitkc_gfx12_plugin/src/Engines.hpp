#pragma once

#include "JitkcRuntime.hpp"
#include "Heuristic.hpp"
#include "PluginCommon.hpp"

#include <atomic>
#include <cstdlib>
#include <memory>
#include <hipdnn_plugin_sdk/interfaces/IEngine.hpp>

#include <algorithm>
#include <string>
#include <vector>

namespace jitkc_plugin
{

inline std::string jitkcKernelsRoot()
{
    if(const char* envRoot = std::getenv("JITKC_KERNELS_DIR"); envRoot && *envRoot)
        return std::string(envRoot);
#ifdef JITKC_DEFAULT_KERNELS_DIR
    return std::string(JITKC_DEFAULT_KERNELS_DIR);
#else
    return std::string("kernels");
#endif
}
inline std::string kernelDescPath(const char* rel)
{
    return jitkcKernelsRoot() + "/" + rel;
}

// ============================================================================
// 1. Winograd F(4,3) 4-stage engine (wino43)
// ============================================================================
class Wino43Plan : public hipdnn_plugin_sdk::IPlan<Handle>
{
public:
    Wino43Plan(ConvProblem prob,
               const jitkcArtifact_t* filterArt,
               const jitkcArtifact_t* inputArt,
               std::shared_ptr<std::atomic<const jitkcArtifact_t*>> activeGemmArt,
               const jitkcArtifact_t* outputArt)
        : _prob(prob)
        , _filterArt(filterArt)
        , _inputArt(inputArt)
        , _activeGemmArt(std::move(activeGemmArt))
        , _outputArt(outputArt)
    {
        _th = (_prob.P + 3) / 4;
        _tw = (_prob.Q + 3) / 4;
        _mTiles = _prob.N * _th * _tw;
        auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        _uBytes = align256(size_t(36) * _prob.K * _prob.C * 2);
        _vBytes = align256(size_t(36) * _mTiles * _prob.C * 2);
        _mBytes = align256(size_t(36) * _mTiles * _prob.K * 2);
    }

    ~Wino43Plan() override
    {
        if(_cachedUDev)
        {
            (void)hipDeviceSynchronize();
            (void)hipFree(_cachedUDev);
            _cachedUDev = nullptr;
        }
    }
    size_t getWorkspaceSize(const Handle&) const override
    {
        return _uBytes + _vBytes + _mBytes;
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace) const override
    {
        if(!workspace)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "Wino43Plan requires non-null workspace");
        }
        void* xPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.xUid);
        void* wPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.wUid);
        void* yPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.yUid);

        auto* ws = static_cast<uint8_t*>(workspace);
        void* uPtr = ws;
        void* vPtr = ws + _uBytes;
        void* mPtr = ws + _uBytes + _vBytes;

        hipStream_t stream = handle.getStream();
        jitkcDiag_t* d = nullptr;

        auto launch = [&](const jitkcArtifact_t* art, jitkcArgs_t* a) {
            auto st = jitkcLaunch(art, a, stream, &d);
            jitkcArgsDestroy(a);
            if(st != JITKC_STATUS_SUCCESS)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    "jitkcLaunch failed in Wino43Plan: " + diagToString(d));
            }
        };

        // 1. filter_xform (with per-plan cached U when wPtr is unchanged)
        const char* fcEnv = std::getenv("JITKC_WINO_FILTER_CACHE");
        // Opt-in only: assumes immutable filter weights at the cached pointer across calls.
        const bool useFilterCache = (fcEnv && std::string(fcEnv) == "1");
        void* gemmUPtr = uPtr;
        if(useFilterCache)
        {
            std::lock_guard<std::mutex> lock(_cacheMu);
            if(_cachedUDev && _cachedWPtr == wPtr)
            {
                gemmUPtr = _cachedUDev;
            }
            else
            {
                if(!_cachedUDev)
                {
                    if(hipMalloc(&_cachedUDev, _uBytes) != hipSuccess)
                        _cachedUDev = nullptr;
                }
                if(_cachedUDev)
                {
                    jitkcArgs_t* a = nullptr;
                    jitkcArgsCreate(&a);
                    jitkcArgsSetPtr(a, "w", wPtr);
                    jitkcArgsSetPtr(a, "u", _cachedUDev);
                    jitkcArgsSetInt(a, "K", _prob.K);
                    jitkcArgsSetInt(a, "C", _prob.C);
                    launch(_filterArt, a);
                    (void)hipStreamSynchronize(handle.getStream());
                    _cachedWPtr = wPtr;
                    gemmUPtr = _cachedUDev;
                }
                else
                {
                    jitkcArgs_t* a = nullptr;
                    jitkcArgsCreate(&a);
                    jitkcArgsSetPtr(a, "w", wPtr);
                    jitkcArgsSetPtr(a, "u", uPtr);
                    jitkcArgsSetInt(a, "K", _prob.K);
                    jitkcArgsSetInt(a, "C", _prob.C);
                    launch(_filterArt, a);
                }
            }
        }
        else
        {
            jitkcArgs_t* a = nullptr;
            jitkcArgsCreate(&a);
            jitkcArgsSetPtr(a, "w", wPtr);
            jitkcArgsSetPtr(a, "u", uPtr);
            jitkcArgsSetInt(a, "K", _prob.K);
            jitkcArgsSetInt(a, "C", _prob.C);
            launch(_filterArt, a);
        }
        // 2. input_xform
        {
            jitkcArgs_t* a = nullptr;
            jitkcArgsCreate(&a);
            jitkcArgsSetPtr(a, "x", xPtr);
            jitkcArgsSetPtr(a, "v", vPtr);
            jitkcArgsSetInt(a, "N", _prob.N);
            jitkcArgsSetInt(a, "H", _prob.H);
            jitkcArgsSetInt(a, "W", _prob.W);
            jitkcArgsSetInt(a, "C", _prob.C);
            jitkcArgsSetInt(a, "TH", _th);
            jitkcArgsSetInt(a, "TW", _tw);
            jitkcArgsSetInt(a, "pad_h", _prob.padH);
            jitkcArgsSetInt(a, "pad_w", _prob.padW);
            launch(_inputArt, a);
        }
        // 3. gemm
        {
            const jitkcArtifact_t* gemmArt = _activeGemmArt->load(std::memory_order_acquire);
            jitkcArgs_t* a = nullptr;
            jitkcArgsCreate(&a);
            jitkcArgsSetPtr(a, "v", vPtr);
            jitkcArgsSetPtr(a, "u", gemmUPtr);
            jitkcArgsSetPtr(a, "m_out", mPtr);
            jitkcArgsSetInt(a, "M", _mTiles);
            jitkcArgsSetInt(a, "N", _prob.K);
            jitkcArgsSetInt(a, "K", _prob.C);
            launch(gemmArt, a);
        }
        {
            jitkcArgs_t* a = nullptr;
            jitkcArgsCreate(&a);
            jitkcArgsSetPtr(a, "m", mPtr);
            jitkcArgsSetPtr(a, "y", yPtr);
            jitkcArgsSetInt(a, "N", _prob.N);
            jitkcArgsSetInt(a, "OH", _prob.P);
            jitkcArgsSetInt(a, "OW", _prob.Q);
            jitkcArgsSetInt(a, "K", _prob.K);
            jitkcArgsSetInt(a, "TH", _th);
            jitkcArgsSetInt(a, "TW", _tw);
            launch(_outputArt, a);
        }
    }

private:
    ConvProblem _prob;
    const jitkcArtifact_t* _filterArt;
    const jitkcArtifact_t* _inputArt;
    std::shared_ptr<std::atomic<const jitkcArtifact_t*>> _activeGemmArt;
    const jitkcArtifact_t* _outputArt;
    int64_t _th = 0, _tw = 0, _mTiles = 0;
    size_t _uBytes = 0, _vBytes = 0, _mBytes = 0;
    mutable std::mutex _cacheMu;
    mutable void* _cachedWPtr = nullptr;
    mutable void* _cachedUDev = nullptr;
};

class Wino43Engine : public hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>
{
public:
    static constexpr const char* K_NAME = "JITKC_GFX12_WINO43_ENGINE";

    int64_t id() const override
    {
        return hipdnn_data_sdk::utilities::engineNameToId(K_NAME);
    }

    bool isApplicable(Handle&,
                      const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
        const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
            return false;
        return p.isFp16 && p.isNhwc && !p.is3d && p.G == 1 && p.R == 3 && p.S == 3
               && p.strideH == 1 && p.strideW == 1 && p.dilH == 1 && p.dilW == 1
               && p.padH == p.postPadH && p.padW == p.postPadW && (p.C % 16 == 0)
               && (p.K % 16 == 0) && p.C >= 32 && p.K >= 32;
    }

    void getDetails(Handle& handle,
                    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
                    hipdnnPluginConstData_t& detailsOut) const override
    {
        buildEngineDetails(handle, id(), detailsOut);
    }

    size_t getMaxWorkspaceSize(
        const Handle&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&) const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
            return 0;
        int64_t th = (p.P + 3) / 4;
        int64_t tw = (p.Q + 3) / 4;
        int64_t mTiles = p.N * th * tw;
        auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        return align256(size_t(36) * p.K * p.C * 2) + align256(size_t(36) * mTiles * p.C * 2)
               + align256(size_t(36) * mTiles * p.K * 2);
    }

    void initializeExecutionContext(
        const Handle&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&,
        Context& executionContext) const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "Wino43Engine: unsupported graph");
        }
        auto& rt = JitkcRuntime::instance();
        const auto* filterArt = rt.compileCached(kernelDescPath("conv/winograd/wino43_filter_xform.jitkcd.json"), "{}");
        const auto* inputArt  = rt.compileCached(kernelDescPath("conv/winograd/wino43_input_xform.jitkcd.json"), "{}");
        const auto* outputArt = rt.compileCached(kernelDescPath("conv/winograd/wino43_output_xform.jitkcd.json"), "{}");

        // BIR-calibrated roofline + wave-quantization K=1 selection (Improvement 1)
        int64_t mGemm = p.N * ((p.P + 3) / 4) * ((p.Q + 3) / 4);
        const auto& cands = wino43Candidates();
        std::string gemmKnobs = cands.front().knobsJson;
        double bestScore = 1e30;
        for(const auto& c : cands)
        {
            const double s = scoreGemmCandidate(mGemm, p.K, p.C, 36, c);
            if(s < bestScore)
            {
                bestScore = s;
                gemmKnobs = c.knobsJson;
            }
        }

        const std::string gemmDesc = kernelDescPath("conv/winograd/wino43_gemm.jitkcd.json");
        const char* twoTrackEnv = std::getenv("JITKC_TWO_TRACK");
        const bool twoTrack = (twoTrackEnv && std::string(twoTrackEnv) == "1");
        const std::string baselineKnobs
            = R"({"bm":64,"bn":64,"bk":32,"waves_m":2,"waves_n":2,"vec":8,"swz":1,"stages":1,"gm":4})";

        std::shared_ptr<std::atomic<const jitkcArtifact_t*>> activeGemmArt;
        if(twoTrack && gemmKnobs != baselineKnobs && !rt.isCached(gemmDesc, gemmKnobs))
        {
            const auto* baseArt = rt.compileCached(gemmDesc, baselineKnobs);
            activeGemmArt = std::make_shared<std::atomic<const jitkcArtifact_t*>>(baseArt);
            rt.submitAsyncCompile(
                gemmDesc,
                gemmKnobs,
                [](const std::string& k) { return stepDownGemmKnobs(k, true); },
                [activeGemmArt](const jitkcArtifact_t* specArt) {
                    if(specArt)
                        activeGemmArt->store(specArt, std::memory_order_release);
                });
        }
        else
        {
            const auto* gemmArt = rt.compileWithElfCheck(
                gemmDesc,
                gemmKnobs,
                [](const std::string& k) { return stepDownGemmKnobs(k, true); });
            activeGemmArt = std::make_shared<std::atomic<const jitkcArtifact_t*>>(gemmArt);
        }
        executionContext.setPlan(
            std::make_unique<Wino43Plan>(p, filterArt, inputArt, activeGemmArt, outputArt));
    }
};

// ============================================================================
// 2. Implicit GEMM WMMA engine (conv_fwd_igemm_wmma_gfx12)
// ============================================================================
class IgemmWmmaPlan : public hipdnn_plugin_sdk::IPlan<Handle>
{
public:
    IgemmWmmaPlan(ConvProblem prob,
                  std::shared_ptr<std::atomic<const jitkcArtifact_t*>> activeArt,
                  int splitK = 1)
        : _prob(prob)
        , _activeArt(std::move(activeArt))
        , _splitK(splitK)
    {
    }
    IgemmWmmaPlan(ConvProblem prob, const jitkcArtifact_t* art)
        : _prob(prob)
        , _activeArt(std::make_shared<std::atomic<const jitkcArtifact_t*>>(art))
    {
    }

    size_t getWorkspaceSize(const Handle&) const override
    {
        return 0;
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void*) const override
    {
        void* xPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.xUid);
        void* wPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.wUid);
        void* yPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.yUid);

        jitkcArgs_t* a = nullptr;
        jitkcArgsCreate(&a);
        jitkcArgsSetPtr(a, "x", xPtr);
        jitkcArgsSetPtr(a, "w", wPtr);
        jitkcArgsSetPtr(a, "y", yPtr);
        jitkcArgsSetInt(a, "N", _prob.N);
        jitkcArgsSetInt(a, "C", _prob.C);
        jitkcArgsSetInt(a, "D", _prob.D);
        jitkcArgsSetInt(a, "H", _prob.H);
        jitkcArgsSetInt(a, "W", _prob.W);
        jitkcArgsSetInt(a, "K", _prob.K);
        jitkcArgsSetInt(a, "G", _prob.G);
        jitkcArgsSetInt(a, "Z", _prob.Z);
        jitkcArgsSetInt(a, "P", _prob.P);
        jitkcArgsSetInt(a, "Q", _prob.Q);
        jitkcArgsSetInt(a, "T", _prob.T);
        jitkcArgsSetInt(a, "R", _prob.R);
        jitkcArgsSetInt(a, "S", _prob.S);
        jitkcArgsSetInt(a, "pad_d", _prob.padD);
        jitkcArgsSetInt(a, "pad_h", _prob.padH);
        jitkcArgsSetInt(a, "pad_w", _prob.padW);
        jitkcArgsSetInt(a, "stride_d", _prob.strideD);
        jitkcArgsSetInt(a, "stride_h", _prob.strideH);
        jitkcArgsSetInt(a, "stride_w", _prob.strideW);
        jitkcArgsSetInt(a, "dil_d", _prob.dilD);
        jitkcArgsSetInt(a, "dil_h", _prob.dilH);
        jitkcArgsSetInt(a, "dil_w", _prob.dilW);

        if(_splitK > 1)
        {
            const size_t yBytes
                = static_cast<size_t>(_prob.N) * _prob.Z * _prob.P * _prob.Q * _prob.K * 2;
            const hipError_t msErr = hipMemsetAsync(yPtr, 0, yBytes, handle.getStream());
            if(msErr != hipSuccess)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    "hipMemsetAsync failed before Split-K launch");
            }
        }
        jitkcDiag_t* d = nullptr;
        const jitkcArtifact_t* art = _activeArt->load(std::memory_order_acquire);
        auto st = jitkcLaunch(art, a, handle.getStream(), &d);
        jitkcArgsDestroy(a);
        if(st != JITKC_STATUS_SUCCESS)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "jitkcLaunch failed in IgemmWmmaPlan: " + diagToString(d));
        }
    }

private:
    ConvProblem _prob;
    std::shared_ptr<std::atomic<const jitkcArtifact_t*>> _activeArt;
    int _splitK = 1;
};

class IgemmWmmaEngine : public hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>
{
public:
    static constexpr const char* K_NAME = "JITKC_GFX12_IGEMM_WMMA_ENGINE";

    int64_t id() const override
    {
        return hipdnn_data_sdk::utilities::engineNameToId(K_NAME);
    }

    bool isApplicable(Handle&,
                      const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
        const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
            return false;
        if(!p.isFp16 || !p.isNhwc)
            return false;
        if(p.G > 1)
            return false;
        // Yield 3x3 stride-1 to Wino43Engine when Wino43 is applicable
        if(!p.is3d && p.R == 3 && p.S == 3 && p.strideH == 1 && p.strideW == 1 && p.dilH == 1
           && p.dilW == 1 && p.padH == p.postPadH && p.padW == p.postPadW && (p.C % 16 == 0)
           && (p.K % 16 == 0) && p.C >= 32 && p.K >= 32)
            return false;
        return (p.C % 4 == 0) && (p.K % 4 == 0) && p.padD == p.postPadD
               && p.padH == p.postPadH && p.padW == p.postPadW;
    }

    void getDetails(Handle& handle,
                    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
                    hipdnnPluginConstData_t& detailsOut) const override
    {
        buildEngineDetails(handle, id(), detailsOut);
    }

    size_t getMaxWorkspaceSize(
        const Handle&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&) const override
    {
        return 0;
    }

    void initializeExecutionContext(
        const Handle&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&,
        Context& executionContext) const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "IgemmWmmaEngine: unsupported graph");
        }
        std::string descPath = kernelDescPath("conv/direct/conv_fwd_igemm_wmma_gfx12.jitkcd.json");

        jitkcArgs_t* a = nullptr;
        jitkcArgsCreate(&a);
        jitkcArgsSetInt(a, "N", p.N);
        jitkcArgsSetInt(a, "C", p.C);
        jitkcArgsSetInt(a, "D", p.D);
        jitkcArgsSetInt(a, "H", p.H);
        jitkcArgsSetInt(a, "W", p.W);
        jitkcArgsSetInt(a, "K", p.K);
        jitkcArgsSetInt(a, "G", p.G);
        jitkcArgsSetInt(a, "Z", p.Z);
        jitkcArgsSetInt(a, "P", p.P);
        jitkcArgsSetInt(a, "Q", p.Q);
        jitkcArgsSetInt(a, "T", p.T);
        jitkcArgsSetInt(a, "R", p.R);
        jitkcArgsSetInt(a, "S", p.S);
        jitkcArgsSetInt(a, "pad_d", p.padD);
        jitkcArgsSetInt(a, "pad_h", p.padH);
        jitkcArgsSetInt(a, "pad_w", p.padW);
        jitkcArgsSetInt(a, "stride_d", p.strideD);
        jitkcArgsSetInt(a, "stride_h", p.strideH);
        jitkcArgsSetInt(a, "stride_w", p.strideW);
        jitkcArgsSetInt(a, "dil_d", p.dilD);
        jitkcArgsSetInt(a, "dil_h", p.dilH);
        jitkcArgsSetInt(a, "dil_w", p.dilW);

        int64_t mGemm = p.N * p.Z * p.P * p.Q;
        int64_t kpg = p.K / p.G;
        int64_t kGemm = (p.C / p.G) * p.T * p.R * p.S;

        // BIR-calibrated roofline + wave-quantization K=1 selection (Improvement 1)
        const auto& cands = igemmCandidates();
        std::vector<const GemmCandidate*> ranked;
        ranked.reserve(cands.size());
        for(const auto& c : cands)
            ranked.push_back(&c);
        std::sort(ranked.begin(), ranked.end(), [&](const GemmCandidate* lhs, const GemmCandidate* rhs) {
            return scoreGemmCandidate(mGemm, kpg, kGemm, p.G, *lhs)
                   < scoreGemmCandidate(mGemm, kpg, kGemm, p.G, *rhs);
        });

        auto& rt = JitkcRuntime::instance();
        std::string chosen = cands.back().knobsJson;
        int chosenSplitK = 1;
        for(const GemmCandidate* c : ranked)
        {
            if(rt.checkArgs(descPath, c->knobsJson, a))
            {
                chosen = c->knobsJson;
                chosenSplitK = c->splitK;
                break;
            }
        }
        const char* twoTrackEnv = std::getenv("JITKC_TWO_TRACK");
        const bool twoTrack = (twoTrackEnv && std::string(twoTrackEnv) == "1");
        const std::string baselineKnobs = cands.back().knobsJson;

        std::shared_ptr<std::atomic<const jitkcArtifact_t*>> activeArt;
        if(twoTrack && chosen != baselineKnobs && !rt.isCached(descPath, chosen)
           && rt.checkArgs(descPath, baselineKnobs, a))
        {
            jitkcArgsDestroy(a);
            // Track 1: fast-compiling safe baseline
            const auto* baseArt = rt.compileCached(descPath, baselineKnobs);
            activeArt = std::make_shared<std::atomic<const jitkcArtifact_t*>>(baseArt);
            // Track 2: async background specialization with ELF .note check
            rt.submitAsyncCompile(
                descPath,
                chosen,
                [](const std::string& k) { return stepDownGemmKnobs(k, false); },
                [activeArt](const jitkcArtifact_t* specArt) {
                    if(specArt)
                        activeArt->store(specArt, std::memory_order_release);
                });
        }
        else
        {
            jitkcArgsDestroy(a);
            const auto* art = rt.compileWithElfCheck(
                descPath,
                chosen,
                [](const std::string& k) { return stepDownGemmKnobs(k, false); });
            activeArt = std::make_shared<std::atomic<const jitkcArtifact_t*>>(art);
        }
        executionContext.setPlan(std::make_unique<IgemmWmmaPlan>(p, activeArt, chosenSplitK));
    }
};

// ============================================================================
// 3. Depthwise row-tile engine (conv_fwd_dw_rowtile)
// ============================================================================
class DwRowtilePlan : public hipdnn_plugin_sdk::IPlan<Handle>
{
public:
    DwRowtilePlan(ConvProblem prob, const jitkcArtifact_t* art)
        : _prob(prob)
        , _art(art)
    {
    }

    size_t getWorkspaceSize(const Handle&) const override
    {
        return 0;
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void*) const override
    {
        void* xPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.xUid);
        void* wPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.wUid);
        void* yPtr = findBufferPtr(deviceBuffers, numDeviceBuffers, _prob.yUid);

        jitkcArgs_t* a = nullptr;
        jitkcArgsCreate(&a);
        jitkcArgsSetPtr(a, "x", xPtr);
        jitkcArgsSetPtr(a, "w", wPtr);
        jitkcArgsSetPtr(a, "y", yPtr);
        jitkcArgsSetInt(a, "N", _prob.N);
        jitkcArgsSetInt(a, "C", _prob.C);
        jitkcArgsSetInt(a, "H", _prob.H);
        jitkcArgsSetInt(a, "W", _prob.W);
        jitkcArgsSetInt(a, "P", _prob.P);
        jitkcArgsSetInt(a, "Q", _prob.Q);
        jitkcArgsSetInt(a, "R", _prob.R);
        jitkcArgsSetInt(a, "S", _prob.S);
        jitkcArgsSetInt(a, "pad_h", _prob.padH);
        jitkcArgsSetInt(a, "pad_w", _prob.padW);
        jitkcArgsSetInt(a, "stride_h", _prob.strideH);
        jitkcArgsSetInt(a, "stride_w", _prob.strideW);
        jitkcArgsSetInt(a, "dil_h", _prob.dilH);
        jitkcArgsSetInt(a, "dil_w", _prob.dilW);

        jitkcDiag_t* d = nullptr;
        auto st = jitkcLaunch(_art, a, handle.getStream(), &d);
        jitkcArgsDestroy(a);
        if(st != JITKC_STATUS_SUCCESS)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "jitkcLaunch failed in DwRowtilePlan: " + diagToString(d));
        }
    }

private:
    ConvProblem _prob;
    const jitkcArtifact_t* _art;
};

class DwRowtileEngine : public hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>
{
public:
    static constexpr const char* K_NAME = "JITKC_GFX12_DW_ROWTILE_ENGINE";

    int64_t id() const override
    {
        return hipdnn_data_sdk::utilities::engineNameToId(K_NAME);
    }

    bool isApplicable(Handle&,
                      const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
        const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
            return false;
        return p.isFp16 && p.isNhwc && !p.is3d && p.G > 1 && p.G == p.C && p.C == p.K
               && (p.C % 8 == 0) && p.padH == p.postPadH && p.padW == p.postPadW;
    }

    void getDetails(Handle& handle,
                    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
                    hipdnnPluginConstData_t& detailsOut) const override
    {
        buildEngineDetails(handle, id(), detailsOut);
    }

    size_t getMaxWorkspaceSize(
        const Handle&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&) const override
    {
        return 0;
    }

    void initializeExecutionContext(
        const Handle&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&,
        Context& executionContext) const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "DwRowtileEngine: unsupported graph");
        }
        const auto* art = JitkcRuntime::instance().compileCached(
            kernelDescPath("conv/depthwise/conv_fwd_dw_rowtile.jitkcd.json"), "{}");
        executionContext.setPlan(std::make_unique<DwRowtilePlan>(p, art));
    }
};

// ============================================================================
// 4. Grouped WMMA engine (conv_fwd_group_wmma)
// ============================================================================
class GroupWmmaEngine : public hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>
{
public:
    static constexpr const char* K_NAME = "JITKC_GFX12_GROUP_WMMA_ENGINE";

    int64_t id() const override
    {
        return hipdnn_data_sdk::utilities::engineNameToId(K_NAME);
    }

    bool isApplicable(Handle&,
                      const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
        const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
            return false;
        int64_t cg = p.C / p.G;
        return p.isFp16 && p.isNhwc && p.G >= 2 && p.C == p.K && (cg == 2 || cg == 4 || cg == 8 || cg == 16)
               && (p.C % 64 == 0) && p.padD == p.postPadD && p.padH == p.postPadH
               && p.padW == p.postPadW;
    }

    void getDetails(Handle& handle,
                    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
                    hipdnnPluginConstData_t& detailsOut) const override
    {
        buildEngineDetails(handle, id(), detailsOut);
    }

    size_t getMaxWorkspaceSize(
        const Handle&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&) const override
    {
        return 0;
    }

    void initializeExecutionContext(
        const Handle&,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&,
        Context& executionContext) const override
    {
        ConvProblem p;
        if(!ConvProblem::parse(opGraph, p))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "GroupWmmaEngine: unsupported graph");
        }
        int64_t cg = p.C / p.G;
        int64_t pixels = p.N * p.Z * p.P * p.Q;
        int64_t bm = (pixels >= 4096) ? 128 : 64;
        int64_t wavesM = (bm == 128) ? 4 : 2;
        std::string knobs = "{\"cg\":" + std::to_string(cg) + ",\"bm\":" + std::to_string(bm)
                            + ",\"bn\":64,\"waves_m\":" + std::to_string(wavesM)
                            + ",\"waves_n\":2,\"epi\":1}";
        const auto* art = JitkcRuntime::instance().compileCached(kernelDescPath("conv/grouped/conv_fwd_group_wmma.jitkcd.json"), knobs);
        executionContext.setPlan(std::make_unique<IgemmWmmaPlan>(p, art));
    }
};

} // namespace jitkc_plugin
