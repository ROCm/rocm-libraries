// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared pieces of the narrow convolution tree tests (test_conv_narrow.cpp, test_conv_narrow_wrw.cpp): tensor
// layouts and strides, the planners' integer helpers, and a C-API compile cache, catalog domain and launch helper.
#pragma once

#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace jitkc_test::narrow
{

using Dims3 = std::array<int64_t, 3>;
using Strides5 = std::array<int64_t, 5>;

enum class Layout
{
    NCHW,
    NHWC,
    VIEW // channels-last with padded channel rows and batch stride (a slice of a larger tensor)
};

inline Strides5 stridesFor(int64_t n, int64_t c, const Dims3& sp, Layout layout, int64_t& span)
{
    Strides5 s{};
    if(layout == Layout::NCHW)
    {
        s = {c * sp[0] * sp[1] * sp[2], sp[0] * sp[1] * sp[2], sp[1] * sp[2], sp[2], 1};
        span = n * s[0];
        return s;
    }
    const int64_t row = layout == Layout::VIEW ? c + 3 : c;
    s = {0, 1, sp[1] * sp[2] * row, sp[2] * row, row};
    s[0] = sp[0] * s[2] + (layout == Layout::VIEW ? 5 : 0);
    span = n * s[0];
    return s;
}

inline int64_t offset(const Strides5& s, int64_t a, int64_t b, int64_t d, int64_t h, int64_t w)
{
    return a * s[0] + b * s[1] + d * s[2] + h * s[3] + w * s[4];
}

inline int64_t divUp(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}
inline int64_t floorDiv(int64_t a, int64_t b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}
inline int64_t ceilDivS(int64_t a, int64_t b)
{
    return -floorDiv(-a, b);
}

/// Bytes of one image, first element to one past its last.
inline int64_t imageBytes(int64_t channels, const Dims3& ext, const Strides5& st, int64_t es)
{
    int64_t last = (channels - 1) * st[1];
    for(size_t a = 0; a < 3; ++a)
    {
        last += (ext[a] - 1) * st[a + 2];
    }
    return (last + 1) * es;
}

// ---- compiling and launching

struct Kernels
{
    jitkcContext_t* ctx = nullptr;
    std::string target;
    std::map<std::string, jitkcKernel_t*> desc;
    std::map<std::string, std::string> path;
    std::map<std::string, jitkcArtifact_t*> arts; // by descriptor + knobs
    int compiles = 0;
    int compileFailures = 0;

    ~Kernels()
    {
        for(auto& [k, a] : arts)
        {
            if(a != nullptr)
            {
                jitkcArtifactDestroy(a);
            }
        }
        for(auto& [k, d] : desc)
        {
            jitkcKernelDestroy(d);
        }
        if(ctx != nullptr)
        {
            jitkcContextDestroy(ctx);
        }
    }
    Kernels() = default;
    Kernels(const Kernels&) = delete;
    Kernels& operator=(const Kernels&) = delete;

    jitkcKnobs_t* knobs(const std::string& name, const nlohmann::json& kn)
    {
        jitkcKnobs_t* k = nullptr;
        jitkcKnobsCreate(desc.at(name), &k);
        jitkcDiag_t* d = nullptr;
        if(jitkcKnobsSetJson(k, kn.dump().c_str(), &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "knobs %s: %s\n", kn.dump().c_str(), jitkcDiagMessage(d));
        }
        return k;
    }

    /// @p fusion: a jitkc.fusion/v0 request, or null.
    jitkcArtifact_t*
        compile(const std::string& name, const nlohmann::json& kn, const char* fusion = nullptr)
    {
        const std::string key = name + kn.dump() + (fusion != nullptr ? fusion : "");
        const auto it = arts.find(key);
        if(it != arts.end())
        {
            return it->second;
        }
        jitkcKnobs_t* k = knobs(name, kn);
        jitkcDiag_t* d = nullptr;
        jitkcArtifact_t* art = nullptr;
        const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                         .emit = 0,
                                         .fusionJson = fusion,
                                         .flags = 0};
        ++compiles;
        if(jitkcCompile(ctx, desc.at(name), k, target.c_str(), &opts, &art, &d)
           != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr,
                         "compile %s %s: %s\n",
                         name.c_str(),
                         kn.dump().c_str(),
                         jitkcDiagMessage(d));
            art = nullptr;
            ++compileFailures;
        }
        jitkcKnobsDestroy(k);
        arts[key] = art;
        return art;
    }
};

using Ints = std::vector<std::pair<std::string, int64_t>>;

inline jitkcArgs_t* makeArgs(const Ints& ints)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    for(const auto& [n, v] : ints)
    {
        jitkcArgsSetInt(a, n.c_str(), v);
    }
    return a;
}

inline bool launch(jitkcArtifact_t* art, jitkcArgs_t* a)
{
    jitkcDiag_t* d = nullptr;
    if(jitkcLaunch(art, a, nullptr, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
        return false;
    }
    return true;
}

/// The knob vectors of @p name's domain with the given dtype (the product of the schema's knob values).
inline std::vector<nlohmann::json> domain(jitkcKernel_t* k, const std::string& dt)
{
    const auto schema = nlohmann::json::parse(jitkcKernelSchemaJson(k));
    std::vector<nlohmann::json> out{nlohmann::json::object()};
    for(const auto& knob : schema.at("knobs"))
    {
        const std::string name = knob.at("name");
        std::vector<nlohmann::json> next;
        for(const auto& partial : out)
        {
            for(const auto& v : knob.at("values"))
            {
                if(name == "dtype" && v != dt)
                {
                    continue;
                }
                auto p = partial;
                p[name] = v;
                next.push_back(p);
            }
        }
        out.swap(next);
    }
    return out;
}

inline int alignmentOf(const void* p)
{
    const auto a = reinterpret_cast<uintptr_t>(p);
    int align = 16;
    while(align > 1 && a % static_cast<uintptr_t>(align) != 0)
    {
        align /= 2;
    }
    return align;
}

struct Device
{
    int64_t wave = 64;
    int64_t cus = 0;
};

} // namespace jitkc_test::narrow
