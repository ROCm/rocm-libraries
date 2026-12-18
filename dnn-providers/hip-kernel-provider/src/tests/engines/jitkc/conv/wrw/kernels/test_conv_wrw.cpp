// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// conv_wrw (backward weights, K3) through the C API JIT, in f32, f16 and bf16, run as the engine runs it: the
// main kernel writes f32 partials into a workspace split over grid z, then conv_split_reduce (groups 4), or
// conv_wrw_reduce_tile for a packed K C T R S dw of several taps at up to 8 splits, or conv_wrw_reduce_deep for many
// splits into few quads, adds them in a fixed order and writes dw. Checked against an f64 CPU reference, for every knob vector of the descriptor's
// catalog that the target admits (each runs at least once), on NCHW / NHWC packed tensors and strided views, 1-D,
// 2-D and 3-D, groups, strides, dilations, padding before, at and past the filter, odd channel counts and partial
// tiles, both dw layouts (K C T R S, K T R S C), true convolution and several split counts. For every run:
//   - dw and the partials are poisoned first (every element must be written);
//   - a second launch of both kernels must reproduce the partials and dw bit for bit;
//   - one split: the main kernel writes dw itself (as the engine plans it); otherwise
//   - dw must equal, bit for bit, the fixed-order sum of the workspace's partials (four interleaved split groups,
//     then the groups in order) rounded once.
// The f32 accuracy floor (loop 10, gfx1250) writes f64 partials that conv_wrw_reduce_accurate adds in split order in
// f64: its dw must equal that sum rounded once, and lie within one f32 ulp of the reference plus the f64 sums' own
// error bound (2 (n + splits) 2^-53 sum |dy x|); a cancelling-sum case (x offset by 4096) runs for it alone.
// The reference is f64 with compensated (Neumaier) summation, as the original's independent validator's.
// The TF32-class sibling (conv_wrw_tf32) runs as the engine runs it: conv_tf32_split writes three bf16 copies of x
// and dy, the main kernel reduces over the 3N images, then the reduce; within the f32 tolerance plus 3e-5 sum |dy x|
// (the three-bf16 products), on a wide (256 input channels, 9 taps or more) and a small-C (4 input channels) twin of
// each of its catalog's classes, and a long-reduction wide twin whose dw must lie below and above the reference
// about equally often (gfx12's 16-bit WMMA rounds toward -inf: the loops alternate the accumulation's sign).
// The width fold (a width stride dividing the filter width: patchify layers) runs as the engine plans it: conv_wrw_fold_x
// stages channels-first x, the row-loop vectors of unit width stride run the folded problem, conv_wrw_reduce_fold writes
// each folded element to its dw tap; f32 / f16 / bf16, both layouts, a padded (shifted) width and true convolution.
// An infinity in x must propagate as in the reference, and non-finite x and dy as in the zero-padded reference
// (PyTorch's and cuDNN's products: a padding position is an x of 0). A last case puts x and dy past element 2^31 (three images,
// 64-bit image bases; each image within the 32-bit buffer range) and runs when the device has the memory. On the
// emulator (JITKC_TEST_CASES=emu) a subset runs: see emuSelect.
#include "common/error_budget.h"
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace jitkc_test;

namespace
{

using Dims3 = std::array<int64_t, 3>; // d, h, w (1-D and 2-D lead with extent 1)
using Strides5 = std::array<int64_t, 5>; // n, c, d, h, w (dw: k, c, t, r, s)

enum class Layout
{
    NCHW, // packed channels-first
    NHWC, // packed channels-last
    NCHW_VIEW, // channels-first with padded rows, planes, channels and batch (scalar loads)
    NHWC_VIEW, // channels-last with padded channel rows and a padded batch (whole 16-byte vectors)
};

enum class FilterLayout
{
    KCTRS,
    KTRSC,
};

struct Case
{
    const char* name;
    int64_t n, c, k, g;
    Dims3 in, filter, pre, post, stride, dil;
    Layout layout;
    FilterLayout wl;
    bool flip;
    int64_t splits; // the splits the test asks for (at most the steps)
    bool inf; // one x element is +inf
    bool special
        = false; // non-finite dy at the first and last output rows, +inf x at the last input position
    bool floorOnly = false; // f32 accuracy floor vectors only (loop 10): x offset by FLOOR_X_OFFSET
    bool balanced
        = false; // dw must lie below and above the reference about equally often (see tf32Cases)

    Dims3 out() const
    {
        Dims3 o{};
        for(size_t a = 0; a < 3; ++a)
        {
            o[a] = (in[a] + pre[a] + post[a] - dil[a] * (filter[a] - 1) - 1) / stride[a] + 1;
        }
        return o;
    }
    int64_t taps() const
    {
        return filter[0] * filter[1] * filter[2];
    }
};

constexpr Dims3 ONE{1, 1, 1};
constexpr Dims3 ZERO{0, 0, 0};

/// The accuracy floor's loop (its f64 partials and reduce).
constexpr int64_t ACCURATE_LOOP = 10;
/// The cancelling-sum cases' x offset: sum |dy x| is about 4096 x the positions, |dw| about 4096 x their root.
constexpr float FLOOR_X_OFFSET = 4096.0f;

/// Element strides of an (n, c, d, h, w) tensor in @p l, and the elements its span covers.
Strides5 stridesOf(Layout l, int64_t c, const Dims3& e, int64_t vec)
{
    const int64_t d = e[0], h = e[1], w = e[2];
    switch(l)
    {
    case Layout::NCHW:
        return {c * d * h * w, d * h * w, h * w, w, 1};
    case Layout::NHWC:
        return {d * h * w * c, 1, h * w * c, w * c, c};
    case Layout::NCHW_VIEW:
    {
        const int64_t sh = w + 3, sd = h * sh + 2, sc = d * sd + 7;
        return {c * sc + 11, sc, sd, sh, 1};
    }
    case Layout::NHWC_VIEW:
    {
        const int64_t cp = c + 2 * vec, sh = w * cp + vec, sd = h * sh + 2 * vec;
        return {d * sd + 4 * vec, 1, sd, sh, cp};
    }
    }
    return {};
}

int64_t spanOf(int64_t n, int64_t c, const Dims3& e, const Strides5& s)
{
    return (n - 1) * s[0] + (c - 1) * s[1] + (e[0] - 1) * s[2] + (e[1] - 1) * s[3]
           + (e[2] - 1) * s[4] + 1;
}

Strides5 filterStrides(FilterLayout l, int64_t cg, const Dims3& f)
{
    const int64_t t = f[0], r = f[1], s = f[2];
    if(l == FilterLayout::KCTRS)
    {
        return {cg * t * r * s, t * r * s, r * s, s, 1};
    }
    return {t * r * s * cg, 1, r * s * cg, s * cg, cg};
}

Case make(const char* name,
          int64_t n,
          int64_t c,
          int64_t k,
          int64_t g,
          Dims3 in,
          Dims3 f,
          Dims3 pre,
          Dims3 post,
          Dims3 stride,
          Dims3 dil,
          Layout l,
          FilterLayout wl = FilterLayout::KCTRS,
          bool flip = false,
          int64_t splits = 3)
{
    return {name, n, c, k, g, in, f, pre, post, stride, dil, l, wl, flip, splits, false};
}

std::vector<Case> cases()
{
    std::vector<Case> v;
    const Dims3 p1{0, 1, 1};
    v.push_back(make("2-D 3x3 NCHW, partial tiles",
                     2,
                     24,
                     40,
                     1,
                     {1, 17, 19},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NCHW));
    v.push_back(make("2-D 3x3 NHWC, partial tiles",
                     2,
                     24,
                     40,
                     1,
                     {1, 17, 19},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC));
    v.push_back(make("5x5 stride 2 dil 2 NHWC",
                     2,
                     32,
                     32,
                     1,
                     {1, 23, 29},
                     {1, 5, 5},
                     {0, 3, 3},
                     {0, 3, 3},
                     {1, 2, 2},
                     {1, 2, 2},
                     Layout::NHWC));
    v.push_back(make("1-D k9 dil 3 NCHW",
                     2,
                     16,
                     24,
                     1,
                     {1, 1, 200},
                     {1, 1, 9},
                     {0, 0, 12},
                     {0, 0, 12},
                     ONE,
                     {1, 1, 3},
                     Layout::NCHW,
                     FilterLayout::KCTRS,
                     false,
                     5));
    v.push_back(make("1-D k9 dil 3 NHWC",
                     2,
                     16,
                     24,
                     1,
                     {1, 1, 200},
                     {1, 1, 9},
                     {0, 0, 12},
                     {0, 0, 12},
                     ONE,
                     {1, 1, 3},
                     Layout::NHWC,
                     FilterLayout::KTRSC,
                     false,
                     5));
    v.push_back(make("3-D 3x3x3 NHWC, true convolution",
                     1,
                     16,
                     16,
                     1,
                     {6, 7, 9},
                     {3, 3, 3},
                     ONE,
                     ONE,
                     ONE,
                     ONE,
                     Layout::NHWC,
                     FilterLayout::KCTRS,
                     true,
                     2));
    v.push_back(make("3-D 3x3x3 NCHW, true convolution, K T R S C",
                     1,
                     16,
                     16,
                     1,
                     {6, 7, 9},
                     {3, 3, 3},
                     ONE,
                     ONE,
                     ONE,
                     ONE,
                     Layout::NCHW,
                     FilterLayout::KTRSC,
                     true,
                     2));
    v.push_back(make("groups 2, 3x3 NHWC, K T R S C",
                     2,
                     32,
                     48,
                     2,
                     {1, 12, 13},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC,
                     FilterLayout::KTRSC));
    v.push_back(make("groups 2, 3x3 NCHW",
                     2,
                     32,
                     48,
                     2,
                     {1, 12, 13},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NCHW));
    v.push_back(make("small 3-D maps (flat), NHWC",
                     3,
                     64,
                     64,
                     1,
                     {4, 4, 4},
                     {3, 3, 3},
                     ONE,
                     ONE,
                     ONE,
                     ONE,
                     Layout::NHWC,
                     FilterLayout::KCTRS,
                     false,
                     4));
    // Flattened positions (flat 1 / 2): a step spans output rows with carries into the next image (2x2 on 3x5
    // maps: two images and two columns a 32-position step), and strided, dilated, padded taps whose inputs
    // leave x.
    v.push_back(make("small 2-D maps (flat), NHWC, images within a step",
                     7,
                     16,
                     16,
                     1,
                     {1, 4, 6},
                     {1, 2, 2},
                     ZERO,
                     ZERO,
                     ONE,
                     ONE,
                     Layout::NHWC,
                     FilterLayout::KCTRS,
                     false,
                     2));
    v.push_back(make("small 2-D maps (flat), NHWC, stride 2 dilation 2",
                     6,
                     24,
                     40,
                     1,
                     {1, 11, 13},
                     {1, 3, 3},
                     p1,
                     p1,
                     {1, 2, 2},
                     {1, 2, 2},
                     Layout::NHWC));
    v.push_back(make("small 2-D maps (flat), NCHW",
                     4,
                     32,
                     48,
                     1,
                     {1, 6, 6},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NCHW,
                     FilterLayout::KCTRS,
                     false,
                     4));
    // Many splits into few quads (the deep reduce at 304 units): 12 input channels (element loads), and 16
    // channels-last with a K T R S C dw (vector loads, dw channels contiguous).
    // Few, odd channels channels-last (3 in, 5 out): no matrix loop's vectors take them; the FMA output rows do,
    // on matrix-core targets too.
    v.push_back(make("few odd channels, NHWC",
                     2,
                     3,
                     5,
                     1,
                     {1, 17, 19},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC));
    // Small K (K / G <= 4, packed channels-last): the small-K loop's FMA chains (gfx1250).
    v.push_back(
        make("small K, NHWC", 2, 24, 4, 1, {1, 9, 13}, {1, 3, 3}, p1, p1, ONE, ONE, Layout::NHWC));
    v.push_back(make("many splits, few quads, NCHW",
                     8,
                     12,
                     16,
                     1,
                     {1, 10, 10},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NCHW,
                     FilterLayout::KCTRS,
                     false,
                     64));
    v.push_back(make("many splits, few quads, NHWC, K T R S C",
                     8,
                     16,
                     16,
                     1,
                     {1, 10, 10},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC,
                     FilterLayout::KTRSC,
                     true,
                     48));
    v.push_back(make("NCHW view, 3x3 stride 2, padding 1 / 0",
                     2,
                     24,
                     32,
                     1,
                     {1, 21, 22},
                     {1, 3, 3},
                     p1,
                     ZERO,
                     {1, 2, 2},
                     ONE,
                     Layout::NCHW_VIEW));
    v.push_back(make("NHWC view, 3x3",
                     2,
                     24,
                     32,
                     1,
                     {1, 13, 15},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC_VIEW));
    v.push_back(make("1x3 padding past the filter",
                     2,
                     16,
                     16,
                     1,
                     {1, 5, 30},
                     {1, 1, 3},
                     {0, 0, 4},
                     {0, 0, 4},
                     ONE,
                     ONE,
                     Layout::NCHW));
    v.push_back(make("odd channels (layout 0 only)",
                     2,
                     9,
                     13,
                     1,
                     {1, 11, 12},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC));
    v.push_back(make("7x7 stride 2, 13 splits",
                     2,
                     16,
                     32,
                     1,
                     {1, 30, 31},
                     {1, 7, 7},
                     {0, 3, 3},
                     {0, 3, 3},
                     {1, 2, 2},
                     ONE,
                     Layout::NCHW,
                     FilterLayout::KCTRS,
                     false,
                     13));
    v.push_back(make("grouped 3x2 true convolution, K T R S C dw, one split",
                     2,
                     32,
                     48,
                     2,
                     {1, 11, 13},
                     {1, 3, 2},
                     {0, 1, 1},
                     {0, 1, 0},
                     ONE,
                     ONE,
                     Layout::NHWC,
                     FilterLayout::KTRSC,
                     true,
                     1));
    v.push_back(make("3x3 NHWC, one split",
                     2,
                     32,
                     32,
                     1,
                     {1, 9, 16},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC,
                     FilterLayout::KCTRS,
                     false,
                     1));
    v.push_back(make("3x3 NHWC, 9 splits",
                     4,
                     32,
                     32,
                     1,
                     {1, 32, 32},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC,
                     FilterLayout::KCTRS,
                     false,
                     9));
    Case inf = make("infinity in x, 3x3 NCHW",
                    1,
                    16,
                    16,
                    1,
                    {1, 9, 10},
                    {1, 3, 3},
                    p1,
                    p1,
                    ONE,
                    ONE,
                    Layout::NCHW);
    inf.inf = true;
    v.push_back(inf);
    Case infl = make("infinity in x, 3x3 NHWC",
                     1,
                     16,
                     16,
                     1,
                     {1, 9, 10},
                     {1, 3, 3},
                     p1,
                     p1,
                     ONE,
                     ONE,
                     Layout::NHWC);
    infl.inf = true;
    v.push_back(infl);
    Case nf = inf;
    nf.name = "non-finite x and dy, 3x3 NCHW, one split";
    nf.inf = false;
    nf.special = true;
    nf.splits = 1;
    v.push_back(nf);
    Case nfl = infl;
    nfl.name = "non-finite x and dy, 3x3 NHWC, one split";
    nfl.inf = false;
    nfl.special = true;
    nfl.splits = 1;
    v.push_back(nfl);
    // The accuracy floor's cancelling sums (loop 10 only): x = 4096 + u, so an f32 running sum loses about
    // log2(4096 sqrt(n)) bits; the floor's f64 sums keep dw within one f32 ulp.
    Case fl = make("accuracy floor: cancelling sums, 3x3 NCHW",
                   3,
                   12,
                   10,
                   1,
                   {1, 21, 23},
                   {1, 3, 3},
                   p1,
                   p1,
                   ONE,
                   ONE,
                   Layout::NCHW,
                   FilterLayout::KCTRS,
                   false,
                   5);
    fl.floorOnly = true;
    v.push_back(fl);
    Case fll = make("accuracy floor: cancelling sums, 3-D NHWC, true convolution, K T R S C",
                    2,
                    9,
                    17,
                    1,
                    {5, 9, 11},
                    {3, 3, 3},
                    {1, 1, 1},
                    {1, 1, 1},
                    {1, 2, 1},
                    ONE,
                    Layout::NHWC,
                    FilterLayout::KTRSC,
                    true,
                    7);
    fll.floorOnly = true;
    v.push_back(fll);
    return v;
}

int64_t vecOf(const std::string& dt)
{
    return dt == "f32" ? 4 : 8;
}

/// The f64 reference, in dw's storage order (its strides), taps reflected for true convolution.
/// @p flushSubnormals: inputs below the smallest normal f16 (2^-14) read as zero, as gfx90a's f16 MFMA
/// takes them (CDNA2 flushes f16 subnormal MFMA inputs; a subnormal x times an infinite dy is NaN there).
std::vector<double> reference(const Case& cs,
                              const Buf& x,
                              const Strides5& xs,
                              const Buf& y,
                              const Strides5& ys,
                              const Strides5& ws,
                              int64_t wSpan,
                              bool flushSubnormals = false,
                              std::vector<double>* magnitude = nullptr)
{
    const Dims3 o = cs.out();
    const int64_t cg = cs.c / cs.g, kg = cs.k / cs.g;
    std::vector<double> dw(static_cast<size_t>(wSpan), 0.0);
    if(magnitude != nullptr)
    {
        magnitude->assign(static_cast<size_t>(wSpan), 0.0);
    }
    std::vector<double> xd(x.n), yd(y.n);
    const auto in = [&](double v) {
        return flushSubnormals && std::isfinite(v) && std::fabs(v) < 6.103515625e-05 ? 0.0 : v;
    };
    for(size_t i = 0; i < x.n; ++i)
    {
        xd[i] = in(x.get(i));
    }
    for(size_t i = 0; i < y.n; ++i)
    {
        yd[i] = in(y.get(i));
    }
    for(int64_t g = 0; g < cs.g; ++g)
    {
        for(int64_t k = 0; k < kg; ++k)
        {
            for(int64_t c = 0; c < cg; ++c)
            {
                for(int64_t t = 0; t < cs.filter[0]; ++t)
                {
                    for(int64_t r = 0; r < cs.filter[1]; ++r)
                    {
                        for(int64_t s = 0; s < cs.filter[2]; ++s)
                        {
                            // Neumaier's compensated sum (the original's validator's), and sum |dy x|.
                            double acc = 0;
                            double comp = 0;
                            double mag = 0;
                            for(int64_t n = 0; n < cs.n; ++n)
                            {
                                for(int64_t oz = 0; oz < o[0]; ++oz)
                                {
                                    // Zero-padded products (PyTorch's and cuDNN's form): a padding
                                    // position is an x of 0, so a non-finite dy there makes NaN.
                                    const int64_t id
                                        = oz * cs.stride[0] - cs.pre[0] + t * cs.dil[0];
                                    const bool inD = id >= 0 && id < cs.in[0];
                                    for(int64_t op = 0; op < o[1]; ++op)
                                    {
                                        const int64_t ih
                                            = op * cs.stride[1] - cs.pre[1] + r * cs.dil[1];
                                        const bool inH = inD && ih >= 0 && ih < cs.in[1];
                                        for(int64_t oq = 0; oq < o[2]; ++oq)
                                        {
                                            const int64_t iw
                                                = oq * cs.stride[2] - cs.pre[2] + s * cs.dil[2];
                                            const double dv = yd[static_cast<size_t>(
                                                n * ys[0] + (g * kg + k) * ys[1] + oz * ys[2]
                                                + op * ys[3] + oq * ys[4])];
                                            const double xv
                                                = inH && iw >= 0 && iw < cs.in[2]
                                                      ? xd[static_cast<size_t>(
                                                            n * xs[0] + (g * cg + c) * xs[1]
                                                            + id * xs[2] + ih * xs[3] + iw * xs[4])]
                                                      : 0.0;
                                            const double t = dv * xv;
                                            const double next = acc + t;
                                            comp += std::fabs(acc) >= std::fabs(t)
                                                        ? (acc - next) + t
                                                        : (t - next) + acc;
                                            acc = next;
                                            mag += std::fabs(t);
                                        }
                                    }
                                }
                            }
                            const int64_t tt = cs.flip ? cs.filter[0] - 1 - t : t;
                            const int64_t rr = cs.flip ? cs.filter[1] - 1 - r : r;
                            const int64_t ss = cs.flip ? cs.filter[2] - 1 - s : s;
                            const auto at
                                = static_cast<size_t>((g * kg + k) * ws[0] + c * ws[1] + tt * ws[2]
                                                      + rr * ws[3] + ss * ws[4]);
                            // A non-finite sum has no compensation (inf - inf there is NaN).
                            dw[at] = std::isfinite(acc) ? acc + comp : acc;
                            if(magnitude != nullptr)
                            {
                                (*magnitude)[at] = mag;
                            }
                        }
                    }
                }
            }
        }
    }
    return dw;
}

struct ArgsDeleter
{
    void operator()(jitkcArgs_t* a) const
    {
        jitkcArgsDestroy(a);
    }
};
using Args = std::unique_ptr<jitkcArgs_t, ArgsDeleter>;

/// The problem a conv_wrw launch takes.
struct Problem
{
    const Case* cs;
    Strides5 xs, ys, ws;
    int64_t wSpan;
};

/// A row ring's tracks (the provider's wrwRingTrack, the original's ringTrackOf).
struct Track
{
    int64_t len = 0, longClasses = 0;
};
Track ringTrack(int64_t ho, int64_t dh, int64_t rows)
{
    const auto up = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
    const Track uniform{up(ho, dh) + rows - 1, dh};
    if(dh > ho)
    {
        return uniform;
    }
    const auto lenOf = [&](int64_t rho) -> int64_t {
        const int64_t r = rho < ho ? up(ho - rho, dh) : 0;
        return r > 0 ? r + rows - 1 : 0;
    };
    Track t{lenOf(0), 0};
    while(t.longClasses < dh && lenOf(t.longClasses) == t.len)
    {
        ++t.longClasses;
    }
    for(int64_t rho = t.longClasses; rho < dh; ++rho)
    {
        if(lenOf(rho) != t.len - 1)
        {
            return uniform;
        }
    }
    if(t.len < 1 || (t.longClasses < dh && t.len < 2) || t.len > uniform.len)
    {
        return uniform;
    }
    return t;
}

/// A vector's reduction steps on a case and, for the ring (loop 1), its tracks (the plan's tlen, tlong).
struct Work
{
    int64_t steps = 0, tlen = 0, tlong = 0, segs = 0, segRows = 0;
    int64_t sps = 0; // the direct loop (5): its own items a piece (0: steps / the case's splits)
};
/// The direct loop's walk on a case (as the provider's wrwDirectPlan, with the case's splits): row segments of
/// at most half the input rows when there are 8 or more; a stream (tlong 1) at an odd count of splits past one,
/// else cells (tlong 0); pieces (tlen) within min(splits, items).
Work directWorkOf(const Case& cs, const nlohmann::json& kn)
{
    const int64_t tile = kn["tile"].get<int64_t>();
    const int64_t bk = tile / 1000000000, bc = tile / 1000000 % 1000;
    const Dims3 o = cs.out();
    Work w;
    w.segs = cs.in[1] >= 8 ? 2 : 1;
    w.segRows = (cs.in[1] + w.segs - 1) / w.segs;
    w.steps = cs.n * o[0] * w.segs * ((o[2] + 31) / 32);
    const int64_t cg = cs.c / cs.g, kg = cs.k / cs.g;
    const int64_t tiles = cs.g * cs.filter[0] * ((cg + bc - 1) / bc) * ((kg + bk - 1) / bk);
    w.tlong = cs.splits > 1 && cs.splits % 2 == 1 ? 1 : 0;
    if(w.tlong == 0)
    {
        const int64_t want = std::max<int64_t>(1, std::min(cs.splits, w.steps));
        w.sps = (w.steps + want - 1) / want;
        w.tlen = (w.steps + w.sps - 1) / w.sps;
        return w;
    }
    w.sps = (w.steps + cs.splits - 2) / (cs.splits - 1);
    w.tlen = 1;
    for(int64_t t = 0; t < std::min(tiles, w.sps); ++t)
    {
        w.tlen = std::max(w.tlen, (t * w.steps + w.steps - 1) / w.sps - t * w.steps / w.sps + 1);
    }
    return w;
}
Work workOf(const Case& cs, const nlohmann::json& kn)
{
    const int64_t bq = kn["tile"].get<int64_t>() % 10000;
    const Dims3 o = cs.out();
    Work w;
    if(kn["loop"].get<int64_t>() == 5)
    {
        return directWorkOf(cs, kn);
    }
    if(kn["loop"].get<int64_t>() == 7)
    {
        // Packed rows (the provider's): rows of wo + (s - 1) dw / sw columns, bq / that a step.
        w.segs = o[2]
                 + (kn["s"].get<int64_t>() - 1) * kn["dw"].get<int64_t>() / kn["sw"].get<int64_t>();
        w.segRows = std::max<int64_t>(bq / std::max<int64_t>(w.segs, 1), 1);
        w.steps = cs.n * o[0] * ((o[1] + w.segRows - 1) / w.segRows);
        return w;
    }
    if(kn["loop"].get<int64_t>() == 4 || kn["loop"].get<int64_t>() == 0
       || kn["loop"].get<int64_t>() == 6)
    {
        w.steps = cs.n * o[0] * o[1] * ((o[2] + bq - 1) / bq);
        return w;
    }
    if(kn["loop"].get<int64_t>() == 3)
    {
        const Track t = ringTrack(o[1], cs.dil[1], cs.filter[1]);
        w.tlen = t.len;
        w.tlong = t.longClasses;
        w.steps = cs.n * o[0] * ((o[2] + bq - 1) / bq)
                  * (t.longClasses * t.len
                     + (cs.dil[1] - t.longClasses) * std::max<int64_t>(t.len - 1, 0));
        return w;
    }
    if(kn["loop"].get<int64_t>() == 1)
    {
        const bool phased = cs.stride[1] > 1;
        const int64_t dh = phased ? 1 : cs.dil[1];
        const Track t = phased ? Track{o[1] + kn["taps"].get<int64_t>() - 1, 1}
                               : ringTrack(o[1], cs.dil[1], cs.filter[1]);
        w.tlen = t.len;
        w.tlong = t.longClasses;
        w.steps
            = cs.n * o[0] * ((o[2] + bq - 1) / bq)
              * (t.longClasses * t.len + (dh - t.longClasses) * std::max<int64_t>(t.len - 1, 0));
        return w;
    }
    if(kn["flat"].get<int64_t>() >= 1)
    {
        w.steps = (cs.n * o[0] * o[1] * o[2] + bq - 1) / bq;
        return w;
    }
    w.steps = cs.n * o[0] * o[1] * ((o[2] + bq - 1) / bq);
    return w;
}

Args mainArgs(const Problem& p,
              const Work& work,
              int64_t sps,
              void* x,
              void* y,
              void* partial,
              void* dw = nullptr,
              bool direct = false)
{
    const Case& cs = *p.cs;
    const Dims3 o = cs.out();
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    const std::pair<const char*, int64_t> ints[] = {{"N", cs.n},
                                                    {"C", cs.c},
                                                    {"K", cs.k},
                                                    {"G", cs.g},
                                                    {"D", cs.in[0]},
                                                    {"H", cs.in[1]},
                                                    {"W", cs.in[2]},
                                                    {"Z", o[0]},
                                                    {"P", o[1]},
                                                    {"Q", o[2]},
                                                    {"T", cs.filter[0]},
                                                    {"R", cs.filter[1]},
                                                    {"S", cs.filter[2]},
                                                    {"pad_d", cs.pre[0]},
                                                    {"pad_h", cs.pre[1]},
                                                    {"pad_w", cs.pre[2]},
                                                    {"stride_d", cs.stride[0]},
                                                    {"stride_h", cs.stride[1]},
                                                    {"stride_w", cs.stride[2]},
                                                    {"dil_d", cs.dil[0]},
                                                    {"dil_h", cs.dil[1]},
                                                    {"dil_w", cs.dil[2]},
                                                    {"x_sn", p.xs[0]},
                                                    {"x_sc", p.xs[1]},
                                                    {"x_sd", p.xs[2]},
                                                    {"x_sh", p.xs[3]},
                                                    {"x_sw", p.xs[4]},
                                                    {"y_sn", p.ys[0]},
                                                    {"y_sk", p.ys[1]},
                                                    {"y_sz", p.ys[2]},
                                                    {"y_sp", p.ys[3]},
                                                    {"y_sq", p.ys[4]},
                                                    {"flip", cs.flip ? 1 : 0},
                                                    {"sps", sps},
                                                    {"tlen", work.tlen},
                                                    {"tlong", work.tlong},
                                                    {"segs", work.segs},
                                                    {"segrows", work.segRows},
                                                    {"direct", direct ? 1 : 0},
                                                    {"w_s1", p.ws[2]},
                                                    {"w_s2", p.ws[3]},
                                                    {"w_s3", p.ws[4]},
                                                    {"w_s4", p.ws[0]},
                                                    {"w_s5", p.ws[1]}};
    for(const auto& [n, v] : ints)
    {
        jitkcArgsSetInt(a, n, v);
    }
    jitkcArgsSetPtr(a, "x", x);
    jitkcArgsSetPtr(a, "y", y);
    jitkcArgsSetPtr(a, "partial", partial);
    jitkcArgsSetPtr(a, "grad_w", dw);
    return Args(a);
}

/// The reduce over the partials: [G][T][R][S][kg][cg] slabs into dw's view.
Args reduceArgs(const Problem& p, int64_t splits, const void* partial, void* dw)
{
    const Case& cs = *p.cs;
    const int64_t kg = cs.k / cs.g, cg = cs.c / cs.g;
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    const std::pair<const char*, int64_t> ints[] = {{"e0", cs.g},
                                                    {"e1", cs.filter[0]},
                                                    {"e2", cs.filter[1]},
                                                    {"e3", cs.filter[2]},
                                                    {"e4", kg},
                                                    {"e5", cg},
                                                    {"slab", cs.g * cs.taps() * kg * cg},
                                                    {"splits", splits},
                                                    {"y_s0", kg * p.ws[0]},
                                                    {"y_s1", p.ws[2]},
                                                    {"y_s2", p.ws[3]},
                                                    {"y_s3", p.ws[4]},
                                                    {"y_s4", p.ws[0]},
                                                    {"y_s5", p.ws[1]}};
    for(const auto& [n, v] : ints)
    {
        jitkcArgsSetInt(a, n, v);
    }
    jitkcArgsSetFloat(a, "alpha", 1.0);
    jitkcArgsSetFloat(a, "beta", 0.0);
    jitkcArgsSetPtr(a, "partial", partial);
    jitkcArgsSetPtr(a, "y", dw);
    return Args(a);
}

/// The tile reduce's tiling (the provider's wrwReduceTileFor, the original's reduceTileFor).
struct TileSpec
{
    int64_t tileK = 0, tileC = 0, tilesK = 0, tilesC = 0, blocks = 0;
};
TileSpec reduceTile(int64_t groups, int64_t kg, int64_t cg, int64_t taps, int64_t units)
{
    const auto up = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
    TileSpec t;
    const int64_t ldsChannels = 4096 / std::max<int64_t>(taps, 1) / 4 * 4;
    int64_t tileC = std::min({up(cg, 4) * 4, int64_t{128}, ldsChannels});
    if(tileC < 4)
    {
        return t;
    }
    const int64_t wanted = 2 * units;
    const auto blocksAt = [&](int64_t k, int64_t c) { return groups * up(kg, k) * up(cg, c); };
    while(tileC > 16 && blocksAt(1, tileC) < wanted)
    {
        tileC = std::max<int64_t>(16, tileC / 2 / 4 * 4);
    }
    int64_t tileK = 1;
    for(int64_t k = 4; k > 1; k /= 2)
    {
        if(k * tileC * taps <= 4096 && blocksAt(k, tileC) >= wanted)
        {
            tileK = k;
            break;
        }
    }
    t.tileK = std::min(tileK, kg);
    t.tileC = tileC;
    t.tilesK = up(kg, t.tileK);
    t.tilesC = up(cg, tileC);
    t.blocks = blocksAt(t.tileK, tileC);
    return t;
}

/// The provider's choice of the tile reduce: dw packed K C T R S, several taps, at most 8 splits.
bool takesTileReduce(const Problem& p, int64_t splits)
{
    const Case& cs = *p.cs;
    const int64_t taps = cs.taps(), cg = cs.c / cs.g;
    const bool kctrs = (cg == 1 || p.ws[1] == taps)
                       && (cs.filter[0] == 1 || p.ws[2] == cs.filter[1] * cs.filter[2])
                       && (cs.filter[1] == 1 || p.ws[3] == cs.filter[2])
                       && (cs.filter[2] == 1 || p.ws[4] == 1);
    return kctrs && taps >= 2 && splits <= 8;
}

/// The tile reduce over the partials into dw (K C T R S). The planner's dispatch units alternate with the batch's
/// parity (304 even, 4 odd) so both tilings run: narrow tiles of one output channel and wide ones of up to 4.
Args tileArgs(const Problem& p, int64_t splits, const TileSpec& t, const void* partial, void* dw)
{
    const Case& cs = *p.cs;
    const int64_t kg = cs.k / cs.g, cg = cs.c / cs.g;
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    const std::pair<const char*, int64_t> ints[] = {{"G", cs.g},
                                                    {"kg", kg},
                                                    {"cg", cg},
                                                    {"taps", cs.taps()},
                                                    {"splits", splits},
                                                    {"slab", cs.g * cs.taps() * kg * cg},
                                                    {"tileK", t.tileK},
                                                    {"tileC", t.tileC},
                                                    {"tilesK", t.tilesK},
                                                    {"tilesC", t.tilesC},
                                                    {"w_k", p.ws[0]}};
    for(const auto& [n, v] : ints)
    {
        jitkcArgsSetInt(a, n, v);
    }
    jitkcArgsSetPtr(a, "partial", partial);
    jitkcArgsSetPtr(a, "grad_w", dw);
    return Args(a);
}

/// The provider's choice of the deep reduce: at least 32 splits, the split reduce's grid (64 quads a block) within a
/// third of the units; its quads a block (the largest of 64, 32, 16 that still gives every unit two blocks).
int64_t deepQuads(const Problem& p, int64_t splits, int64_t units)
{
    const Case& cs = *p.cs;
    const auto up = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
    const int64_t quads = cs.g * cs.taps() * (cs.k / cs.g) * up(cs.c / cs.g, 4);
    if(splits < 32 || 3 * up(quads, 64) > units)
    {
        return 0;
    }
    int64_t per = 64;
    while(per > 16 && up(quads, per) < 2 * units)
    {
        per /= 2;
    }
    return per;
}

/// The deep reduce over the partials into dw through its strides.
Args deepArgs(const Problem& p, int64_t splits, const void* partial, void* dw)
{
    const Case& cs = *p.cs;
    const int64_t kg = cs.k / cs.g, cg = cs.c / cs.g;
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    const std::pair<const char*, int64_t> ints[] = {{"G", cs.g},
                                                    {"kg", kg},
                                                    {"cg", cg},
                                                    {"T", cs.filter[0]},
                                                    {"R", cs.filter[1]},
                                                    {"S", cs.filter[2]},
                                                    {"splits", splits},
                                                    {"slab", cs.g * cs.taps() * kg * cg},
                                                    {"w_sk", p.ws[0]},
                                                    {"w_sc", p.ws[1]},
                                                    {"w_sd", p.ws[2]},
                                                    {"w_sh", p.ws[3]},
                                                    {"w_sw", p.ws[4]}};
    for(const auto& [n, v] : ints)
    {
        jitkcArgsSetInt(a, n, v);
    }
    jitkcArgsSetPtr(a, "partial", partial);
    jitkcArgsSetPtr(a, "grad_w", dw);
    return Args(a);
}

/// The accuracy floor's f64 reduce over its partials into dw through its strides (the deep reduce's parameters).
Args accurateArgs(const Problem& p, int64_t splits, const void* partial, void* dw)
{
    return deepArgs(p, splits, partial, dw);
}

/// The accuracy floor's bound on dw: one f32 ulp of the reference (rounding once, plus the reference's own),
/// the f64 sums' error (2 (n + splits) 2^-53 sum |dy x|: the kernel's position-ordered sums and the reduce's
/// split-ordered one), and the smallest f32 subnormal. Returns max |got - ref| / bound over the finite
/// references (non-finite ones are maxError's).
double floorError(const Buf& got,
                  const std::vector<double>& ref,
                  const std::vector<double>& magnitude,
                  const Problem& p,
                  int64_t splits)
{
    const Case& cs = *p.cs;
    const Dims3 o = cs.out();
    const double terms = static_cast<double>(cs.n * o[0] * o[1] * o[2] + splits);
    double e = 0;
    const int64_t cg = cs.c / cs.g;
    for(int64_t k = 0; k < cs.k; ++k)
    {
        for(int64_t c = 0; c < cg; ++c)
        {
            for(int64_t t = 0; t < cs.filter[0]; ++t)
            {
                for(int64_t r = 0; r < cs.filter[1]; ++r)
                {
                    for(int64_t s = 0; s < cs.filter[2]; ++s)
                    {
                        const auto i = static_cast<size_t>(k * p.ws[0] + c * p.ws[1] + t * p.ws[2]
                                                           + r * p.ws[3] + s * p.ws[4]);
                        if(!std::isfinite(ref[i]))
                        {
                            continue;
                        }
                        const double bound = std::ldexp(std::fabs(ref[i]), -23)
                                             + 2.0 * terms * std::ldexp(magnitude[i], -53)
                                             + std::ldexp(1.0, -149);
                        e = std::max(e, std::fabs(got.get(i) - ref[i]) / bound);
                    }
                }
            }
        }
    }
    return e;
}

struct KnobsDeleter
{
    void operator()(jitkcKnobs_t* k) const
    {
        jitkcKnobsDestroy(k);
    }
};
using Knobs = std::unique_ptr<jitkcKnobs_t, KnobsDeleter>;

Knobs knobsOf(const jitkcKernel_t* kern, const std::string& json)
{
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(kern, &kn);
    if(jitkcKnobsSetJson(kn, json.c_str(), nullptr) != JITKC_STATUS_SUCCESS)
    {
        jitkcKnobsDestroy(kn);
        return nullptr;
    }
    return Knobs(kn);
}

/// Every vector of the descriptor's hipdnn.catalog valid on @p target.
std::vector<std::string>
    catalogOn(const jitkcKernel_t* kern, const std::string& desc, const std::string& target)
{
    std::ifstream f(desc);
    const auto d = nlohmann::json::parse(f);
    std::set<std::string> out;
    for(const auto& entry : d["hipdnn"]["catalog"])
    {
        std::vector<nlohmann::json> partial{nlohmann::json::object()};
        for(auto it = entry.begin(); it != entry.end(); ++it)
        {
            std::vector<nlohmann::json> values;
            if(it.value().is_array())
            {
                values.assign(it.value().begin(), it.value().end());
            }
            else
            {
                values.push_back(it.value());
            }
            std::vector<nlohmann::json> next;
            for(const auto& p : partial)
            {
                for(const auto& v : values)
                {
                    auto q = p;
                    q[it.key()] = v;
                    next.push_back(q);
                }
            }
            partial = std::move(next);
        }
        for(const auto& kv : partial)
        {
            const auto j = kv.dump();
            const auto kn = knobsOf(kern, j);
            if(kn && jitkcCheck(kern, kn.get(), target.c_str(), nullptr) == JITKC_STATUS_SUCCESS)
            {
                out.insert(j);
            }
        }
    }
    return {out.begin(), out.end()};
}

std::map<std::string, jitkcArtifact_t*> compileAll(jitkcContext_t* ctx,
                                                   const jitkcKernel_t* kern,
                                                   const std::string& target,
                                                   const std::vector<std::string>& vectors)
{
    std::map<std::string, jitkcArtifact_t*> out;
    std::mutex m;
    std::atomic<size_t> next{0};
    const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    std::vector<std::thread> pool;
    for(unsigned t = 0; t < threads; ++t)
    {
        pool.emplace_back([&] {
            for(size_t i = next++; i < vectors.size(); i = next++)
            {
                const auto kn = knobsOf(kern, vectors[i]);
                jitkcArtifact_t* art = nullptr;
                jitkcDiag_t* d = nullptr;
                const jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                                                 .emit = 0,
                                                 .fusionJson = nullptr,
                                                 .flags = 0};
                if(!kn
                   || jitkcCompile(ctx, kern, kn.get(), target.c_str(), &opts, &art, &d)
                          != JITKC_STATUS_SUCCESS)
                {
                    std::fprintf(stderr,
                                 "compile %s: %s\n",
                                 vectors[i].c_str(),
                                 d != nullptr ? jitkcDiagMessage(d) : "bad knobs");
                    jitkcDiagDestroy(d);
                    art = nullptr;
                }
                const std::lock_guard<std::mutex> lock(m);
                out[vectors[i]] = art;
            }
        });
    }
    for(auto& t : pool)
    {
        t.join();
    }
    return out;
}

bool launch(const jitkcArtifact_t* art, const jitkcArgs_t* a)
{
    jitkcDiag_t* d = nullptr;
    bool ok = jitkcArtifactCheckArgs(art, a, &d) == JITKC_STATUS_SUCCESS;
    if(!ok)
    {
        std::fprintf(stderr, "check: %s\n", jitkcDiagMessage(d));
    }
    else if(jitkcLaunch(art, a, nullptr, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "launch: %s\n", jitkcDiagMessage(d));
        ok = false;
    }
    jitkcDiagDestroy(d);
    HIP_OK(hipDeviceSynchronize());
    return ok;
}

/// Max error relative to max(1, |ref|) over dw's elements; a non-finite reference must be matched exactly
/// (same infinity, or NaN for NaN); a non-finite result where the reference is finite is infinite error.
double maxError(const Buf& got,
                const std::vector<double>& ref,
                const Problem& p,
                std::string* worstAt = nullptr)
{
    const Case& cs = *p.cs;
    double e = 0;
    const int64_t cg = cs.c / cs.g;
    for(int64_t k = 0; k < cs.k; ++k)
    {
        for(int64_t c = 0; c < cg; ++c)
        {
            for(int64_t t = 0; t < cs.filter[0]; ++t)
            {
                for(int64_t r = 0; r < cs.filter[1]; ++r)
                {
                    for(int64_t s = 0; s < cs.filter[2]; ++s)
                    {
                        const auto i = static_cast<size_t>(k * p.ws[0] + c * p.ws[1] + t * p.ws[2]
                                                           + r * p.ws[3] + s * p.ws[4]);
                        const double g = got.get(i);
                        const double rv = ref[i];
                        const auto note = [&] {
                            if(worstAt != nullptr && worstAt->empty())
                            {
                                char b[160];
                                std::snprintf(b,
                                              sizeof b,
                                              "(first non-finite mismatch k %lld c %lld t %lld r "
                                              "%lld s %lld: "
                                              "got %g, want %g) ",
                                              static_cast<long long>(k),
                                              static_cast<long long>(c),
                                              static_cast<long long>(t),
                                              static_cast<long long>(r),
                                              static_cast<long long>(s),
                                              g,
                                              rv);
                                *worstAt = b;
                            }
                        };
                        if(!std::isfinite(rv))
                        {
                            const bool same = std::isnan(rv) ? std::isnan(g) : g == rv;
                            if(!same)
                            {
                                note();
                                e = std::numeric_limits<double>::infinity();
                            }
                            continue;
                        }
                        if(!std::isfinite(g))
                        {
                            note();
                            e = std::numeric_limits<double>::infinity();
                            continue;
                        }
                        e = std::max(e, std::fabs(g - rv) / std::max(1.0, std::fabs(rv)));
                    }
                }
            }
        }
    }
    return e;
}

/// dw equals the fixed-order sum of the partials (groups 4), rounded once: the number of elements that differ.
/// @p f64: the accuracy floor's f64 partials (8 bytes an element in @p partials' storage), summed in split order in
/// f64 from 0, then rounded once.
int64_t sumMismatches(const Buf& dw,
                      const std::vector<float>& partials,
                      int64_t splits,
                      const Problem& p,
                      bool f64 = false)
{
    const Case& cs = *p.cs;
    const int64_t kg = cs.k / cs.g, cg = cs.c / cs.g, taps = cs.taps();
    const int64_t slab = cs.g * taps * kg * cg;
    int64_t bad = 0;
    for(int64_t g = 0; g < cs.g; ++g)
    {
        for(int64_t tap = 0; tap < taps; ++tap)
        {
            const int64_t t = tap / (cs.filter[1] * cs.filter[2]);
            const int64_t r = tap / cs.filter[2] % cs.filter[1];
            const int64_t s = tap % cs.filter[2];
            for(int64_t k = 0; k < kg; ++k)
            {
                for(int64_t c = 0; c < cg; ++c)
                {
                    const int64_t e = ((g * taps + tap) * kg + k) * cg + c;
                    std::array<float, 4> part{0.0f, 0.0f, 0.0f, 0.0f};
                    double wide = 0.0;
                    for(int64_t z = 0; z < splits; ++z)
                    {
                        if(f64)
                        {
                            double v = 0;
                            std::memcpy(&v, &partials[static_cast<size_t>(2 * (z * slab + e))], 8);
                            wide += v;
                        }
                        else
                        {
                            part[static_cast<size_t>(z % 4)]
                                += partials[static_cast<size_t>(z * slab + e)];
                        }
                    }
                    const float sum = f64 ? static_cast<float>(wide)
                                          : ((part[0] + part[1]) + part[2]) + part[3];
                    const auto i = static_cast<size_t>((g * kg + k) * p.ws[0] + c * p.ws[1]
                                                       + t * p.ws[2] + r * p.ws[3] + s * p.ws[4]);
                    if(dw.dt == "f32")
                    {
                        uint32_t a = 0;
                        uint32_t b = 0;
                        std::memcpy(&a, &sum, 4);
                        std::memcpy(&b, &dw.host[i * 4], 4);
                        bad += (a != b && !(std::isnan(sum) && std::isnan(dw.get(i)))) ? 1 : 0;
                    }
                    else
                    {
                        uint16_t b = 0;
                        std::memcpy(&b, &dw.host[i * 2], 2);
                        const uint16_t want = toBits(sum, dw.dt);
                        bad += (want != b && !(std::isnan(sum) && std::isnan(dw.get(i)))) ? 1 : 0;
                    }
                }
            }
        }
    }
    return bad;
}

std::string configName(const std::string& json)
{
    const auto j = nlohmann::json::parse(json);
    char b[160];
    std::snprintf(b,
                  sizeof b,
                  "%s L%d l%d %lld t%d f%d x%d",
                  j["atom"].get<std::string>().c_str(),
                  j["loop"].get<int>(),
                  j["layout"].get<int>(),
                  static_cast<long long>(j["tile"].get<int64_t>()),
                  j["taps"].get<int>(),
                  j["flat"].get<int>(),
                  j["xcd"].get<int>());
    return b;
}

struct Ctx
{
    jitkcContext_t* ctx;
    jitkcKernel_t* kern;
    std::string desc;
    std::string target;
    std::map<std::string, jitkcArtifact_t*> reduce; // by dtype
    std::map<std::string, jitkcArtifact_t*> tile; // the tile reduce, by dtype
    std::map<std::string, jitkcArtifact_t*> deep; // the deep reduce, by dtype and quads ("f16/16")
    jitkcArtifact_t* accurate = nullptr; // the accuracy floor's f64 reduce (f32 dw)
    jitkcKernel_t* tf32
        = nullptr; // conv_wrw_tf32 (the TF32-class sibling), when its descriptor is present
    std::string tf32Desc;
    jitkcArtifact_t* split = nullptr; // conv_tf32_split
    std::map<std::string, jitkcArtifact_t*>
        foldX; // the width fold's staging (conv_wrw_fold_x), by dtype
    std::map<std::string, jitkcArtifact_t*>
        foldReduce; // the width fold's reduce (conv_wrw_reduce_fold), by dtype
};

/// The vectors of @p dt in @p catalog admitted for @p p (facts and applicability, at the test's splits).
std::vector<std::string> admitted(const Ctx& c,
                                  const std::vector<std::string>& catalog,
                                  const Problem& p,
                                  const std::string& dt)
{
    std::vector<std::string> out;
    for(const auto& j : catalog)
    {
        const auto kj = nlohmann::json::parse(j);
        if(kj["dtype"] != dt || (p.cs->floorOnly && kj["loop"].get<int64_t>() != ACCURATE_LOOP))
        {
            continue;
        }
        const Work work = workOf(*p.cs, kj);
        const int64_t want = std::max<int64_t>(1, std::min(work.steps, p.cs->splits));
        const Args a = mainArgs(p,
                                work,
                                work.sps > 0 ? work.sps : (work.steps + want - 1) / want,
                                nullptr,
                                nullptr,
                                nullptr);
        const auto kn = knobsOf(c.kern, j);
        if(kn
           && jitkcKernelCheckArgs(c.kern, kn.get(), c.target.c_str(), a.get(), nullptr)
                  == JITKC_STATUS_SUCCESS)
        {
            out.push_back(j);
        }
    }
    return out;
}

/// Runs @p art on @p p as the engine does: main + reduce, or at one split main alone writing dw (direct 1, the
/// partials untouched); the partials and dw stay in their buffers.
bool runPlan(const Ctx& c,
             const jitkcArtifact_t* art,
             const std::string& json,
             const Problem& p,
             const std::string& dt,
             void* x,
             void* y,
             void* partial,
             void* dw,
             int64_t* splitsOut)
{
    const auto kj = nlohmann::json::parse(json);
    const Work work = workOf(*p.cs, kj);
    const int64_t steps = work.steps;
    const int64_t want = std::max<int64_t>(1, std::min(steps, p.cs->splits));
    // The direct loop (5) walks its own pieces (directWorkOf): tlen of them.
    const int64_t sps = work.sps > 0 ? work.sps : (steps + want - 1) / want;
    const int64_t splits = work.sps > 0 ? work.tlen : (steps + sps - 1) / sps;
    *splitsOut = splits;
    if(splits == 1)
    {
        const Args direct = mainArgs(p, work, sps, x, y, partial, dw, true);
        return launch(art, direct.get());
    }
    const Args ma = mainArgs(p, work, sps, x, y, partial, dw, false);
    if(kj["loop"].get<int64_t>() == ACCURATE_LOOP)
    {
        const Args aa = accurateArgs(p, splits, partial, dw);
        return launch(art, ma.get()) && launch(c.accurate, aa.get());
    }
    if(takesTileReduce(p, splits))
    {
        const Case& cs = *p.cs;
        const TileSpec t
            = reduceTile(cs.g, cs.k / cs.g, cs.c / cs.g, cs.taps(), cs.n % 2 == 0 ? 304 : 4);
        if(t.blocks > 0)
        {
            const Args ta = tileArgs(p, splits, t, partial, dw);
            return launch(art, ma.get()) && launch(c.tile.at(dt), ta.get());
        }
    }
    const int64_t dq = deepQuads(p, splits, p.cs->n % 2 == 0 ? 304 : 4);
    if(dq > 0)
    {
        const Args da = deepArgs(p, splits, partial, dw);
        return launch(art, ma.get()) && launch(c.deep.at(dt + "/" + std::to_string(dq)), da.get());
    }
    const Args ra = reduceArgs(p, splits, partial, dw);
    return launch(art, ma.get()) && launch(c.reduce.at(dt), ra.get());
}

/// One case per row-ring class (layout, filter width s, width stride sw and dilation dw, ring rows) of the catalog:
/// 48 channels in and out (partial tiles; 45 out for align 2, whose dy units start at any element), padding centring the filter, a height stride when the class is a
/// stride phase of a taller filter (ceil(s / sw) rows), dilated rows at the width dilation.
std::vector<Case> ringCases(const std::vector<std::string>& catalog)
{
    static std::deque<std::string> names;
    // (loop, layout, s, sw, dw, taps, align, staged, vec) of the baked-geometry loops (0 rows, 1 ring, 3 FMA ring, 4 FMA rows,
    // 5 direct; staged: the ring's wq stages).
    std::set<std::array<int64_t, 9>> classes;
    for(const auto& j : catalog)
    {
        const auto kj = nlohmann::json::parse(j);
        const int64_t loop = kj["loop"].get<int64_t>();
        if(loop == 0 || loop == 1 || loop == 3 || loop == 4 || loop == 5 || loop == 6 || loop == 7)
        {
            classes.insert({loop,
                            kj["layout"].get<int64_t>(),
                            kj["s"].get<int64_t>(),
                            kj["sw"].get<int64_t>(),
                            kj["dw"].get<int64_t>(),
                            kj["taps"].get<int64_t>(),
                            kj["align"].get<int64_t>(),
                            loop == 1 && kj["wq"].get<int64_t>() > 0 ? int64_t{1} : int64_t{0},
                            kj["vec"].get<int64_t>()});
        }
    }
    std::vector<Case> out;
    for(const auto& [loop, layout, s, sw, dw, rows, align, staged, vec] : classes)
    {
        // Loop 1: a stride-phase class of a taller filter when ceil(s / sw) rows; loops 0 and 4: `rows` filter rows
        // at the width stride along height too; loop 3: unit strides.
        const bool phased = loop == 1 && sw > 1 && (s + sw - 1) / sw == rows;
        const int64_t r = phased ? s : rows;
        const int64_t sh = phased || loop == 4 || loop == 0 || loop == 6 || loop == 7 ? sw : 1;
        const int64_t dh = !phased && r > 1 ? dw : 1;
        // Padding (pre, post) covering the filter's reach; rows of whole vectors where the class needs them.
        const int64_t pw = (s - 1) * dw / 2, ph = (r - 1) * dh / 2;
        const int64_t pwPost = (s - 1) * dw - pw;
        const int64_t whole = align == 1 ? 8 : (loop != 1 && layout == 0 && vec > 1 ? vec : 1);
        // Packed rows (loop 7): a narrow output (two packed rows a step at least).
        int64_t w = loop == 7 ? 9 : (staged != 0 ? 8 : (s - 1) * dw + 37);
        for(;; ++w)
        {
            const int64_t q = (w + pw + pwPost - dw * (s - 1) - 1) / sw + 1;
            if(w % whole == 0 && q % whole == 0)
            {
                break;
            }
        }
        const int64_t h = (r - 1) * dh + 9 + (sh - 1) * 4;
        char b[112];
        std::snprintf(
            b,
            sizeof b,
            "%s %s %lldx%lld s%lld,%lld d%lld,%lld%s",
            loop == 1
                ? "ring"
                : (loop == 5 ? "direct"
                             : (loop == 0 ? "rows"
                                          : (loop == 6   ? "small-C rows"
                                             : loop == 7 ? "packed rows"
                                                         : (loop == 3 ? "fma ring" : "fma rows")))),
            layout == 0 ? "NCHW" : "NHWC",
            static_cast<long long>(r),
            static_cast<long long>(s),
            static_cast<long long>(sh),
            static_cast<long long>(sw),
            static_cast<long long>(dh),
            static_cast<long long>(dw),
            align == 2 ? " K45"
                       : (align == 1 ? " aligned"
                                     : (staged != 0 ? " 8-wide rows"
                                                    : (whole > 1 ? " whole-vector rows" : ""))));
        names.emplace_back(b);
        // Small-C rows: 5 input channels (x by elements, the tile's channels partly empty).
        out.push_back(make(names.back().c_str(),
                           2,
                           loop == 6 ? 5 : 48,
                           align == 2 ? 45 : 48,
                           1,
                           {1, h, w},
                           {1, r, s},
                           {0, ph, pw},
                           {0, ph, pwPost},
                           {1, sh, sw},
                           {1, dh, dw},
                           layout == 0 ? Layout::NCHW : Layout::NHWC,
                           FilterLayout::KCTRS,
                           false,
                           5));
        // Its twin with non-finite x and dy: padding rows and the end of the output row.
        names.emplace_back(std::string(b) + " non-finite");
        Case special = out.back();
        special.name = names.back().c_str();
        special.special = true;
        special.splits = 1; // one split: the kernel writes dw itself (direct)
        out.push_back(special);
        if(loop == 5)
        {
            // One 32-column block and two row segments of different lengths (8 rows with 3 filter rows: 4 + 1
            // padding row in the last; 13 rows with one: 7 and 6), 16 / 32 channels: the WQ items of a step are two
            // segments of one plane, whose own row counts differ; every item runs the step's one count.
            names.emplace_back(std::string(b) + " one column block, uneven segments");
            out.push_back(make(names.back().c_str(),
                               2,
                               16,
                               32,
                               1,
                               {1, r == 3 ? 8 : 13, 6},
                               {1, r, s},
                               {0, ph, pw},
                               {0, ph, pwPost},
                               {1, sh, sw},
                               {1, dh, dw},
                               layout == 0 ? Layout::NCHW : Layout::NHWC));
        }
    }
    return out;
}

/// A case in one dtype and the vectors that run it.
struct Planned
{
    const Case* cs;
    std::string dt;
    Problem p;
    std::vector<std::string> vectors;
    bool emuSkipped = false; // the emulator's subset leaves it out (emuSelect)
};

// ---- The emulator's subset (JITKC_TEST_CASES=emu) ----

/// The problem kinds a case exercises beyond a plain one.
std::vector<std::string> kindsOf(const Case& cs)
{
    const Dims3 o = cs.out();
    std::vector<std::string> k;
    const auto add = [&](bool on, const char* kind) {
        if(on)
        {
            k.emplace_back(kind);
        }
    };
    bool past = false;
    for(size_t a = 0; a < 3; ++a)
    {
        past = past || std::max(cs.pre[a], cs.post[a]) > (cs.filter[a] - 1) * cs.dil[a];
    }
    add(cs.layout == Layout::NCHW_VIEW || cs.layout == Layout::NHWC_VIEW, "strided view");
    add(cs.wl == FilterLayout::KTRSC, "K T R S C dw");
    add(cs.g > 1, "groups");
    add(cs.in[0] > 1 || cs.filter[0] > 1, "3-D");
    add(cs.in[1] == 1 && cs.filter[1] == 1, "1-D");
    add(cs.flip, "true convolution");
    add(cs.stride != ONE, "stride");
    add(cs.dil != ONE, "dilation");
    add(past, "padding past the filter");
    add(cs.c % 4 != 0 || cs.k % 4 != 0, "channels off a vector");
    add(cs.c < 8, "few channels");
    add(o[1] * o[2] < 32, "small maps");
    add(cs.splits == 1, "one split");
    add(cs.splits > 8 && cs.splits < 32, "splits past 8");
    add(cs.splits >= 32, "many splits");
    add(cs.inf, "infinity");
    add(cs.special, "non-finite");
    return k;
}

/// The emulator's runs. A vector's classes: each value of each form of its path (atom, loop, layout): align, staged
/// steps wq, vec, flat, pb, xcd, win; each class of its baked row geometry (s, sw, dw, taps; below); and its dtype on
/// its (atom, loop). The tile only sizes the same code. In the plan's order (cases, then dtypes), the first
/// admitted vector of a new class runs the case; so does the first vector of a path when the case brings a problem
/// kind new to it. @p admittedAny collects every admitted vector.
void emuSelect(std::vector<Planned>& plan, std::set<std::string>& admittedAny)
{
    std::set<std::string> classes;
    std::set<std::string> kinds;
    size_t before = 0;
    size_t after = 0;
    for(Planned& pl : plan)
    {
        std::vector<std::string> keep;
        std::set<std::string> paths;
        for(const auto& j : pl.vectors)
        {
            admittedAny.insert(j);
            const auto kj = nlohmann::json::parse(j);
            const auto knob
                = [&](const char* n) { return std::string(n) + "=" + kj[n].dump() + " "; };
            const std::string path = knob("atom") + knob("loop") + knob("layout");
            // The baked row geometry by class: filter width 1, up to 3 or wider; unit or wider stride and
            // dilation; one filter row a block or several.
            const auto size = [&](const char* n, std::initializer_list<int64_t> edges) {
                int64_t c = 0;
                for(const int64_t e : edges)
                {
                    c += kj[n].get<int64_t>() > e ? 1 : 0;
                }
                return std::string(n) + " class " + std::to_string(c) + " ";
            };
            bool fresh = classes.insert(knob("atom") + knob("loop") + knob("dtype")).second;
            for(const std::string& f :
                {size("s", {1, 3}), size("sw", {1}), size("dw", {1}), size("taps", {1})})
            {
                fresh = classes.insert(path + f).second || fresh;
            }
            for(const char* f : {"align", "wq", "vec", "flat", "pb", "xcd", "win"})
            {
                fresh = classes.insert(path + knob(f)).second || fresh;
            }
            // Problem kinds count per (atom, layout), but the direct write (one split) and non-finite values per path.
            bool adds = false;
            if(paths.insert(path).second)
            {
                for(const auto& k : kindsOf(*pl.cs))
                {
                    const bool perPath = k == "one split" || k == "infinity" || k == "non-finite";
                    adds = kinds.insert((perPath ? path : knob("atom") + knob("layout")) + k).second
                           || adds;
                }
            }
            if(fresh || adds)
            {
                keep.push_back(j);
            }
        }
        before += pl.vectors.size();
        after += keep.size();
        pl.emuSkipped = !pl.vectors.empty() && keep.empty();
        pl.vectors = std::move(keep);
    }
    std::printf("emulator cases (JITKC_TEST_CASES=emu): %zu of %zu config runs (each class, each "
                "problem kind of a "
                "path)\n",
                after,
                before);
}

int runCases(Ctx& c,
             const std::vector<std::string>& catalog,
             int& runs,
             std::set<std::string>& ran,
             std::set<std::string>& admittedAny)
{
    std::vector<Case> all = cases();
    const auto rings = ringCases(catalog);
    all.insert(all.end(), rings.begin(), rings.end());
    std::vector<Planned> plan;
    std::set<std::string> unique;
    for(const Case& cs : all)
    {
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            if(cs.floorOnly && dt != "f32")
            {
                continue;
            }
            const int64_t vec = vecOf(dt);
            Problem p{&cs,
                      stridesOf(cs.layout, cs.c, cs.in, vec),
                      stridesOf(cs.layout, cs.k, cs.out(), vec),
                      filterStrides(cs.wl, cs.c / cs.g, cs.filter),
                      cs.k * (cs.c / cs.g) * cs.taps()};
            plan.push_back(Planned{&cs, dt, p, admitted(c, catalog, p, dt)});
        }
    }
    if(emuCases())
    {
        emuSelect(plan, admittedAny);
    }
    for(const Planned& pl : plan)
    {
        unique.insert(pl.vectors.begin(), pl.vectors.end());
    }
    const auto arts = compileAll(
        c.ctx, c.kern, c.target, std::vector<std::string>(unique.begin(), unique.end()));
    std::printf("compiled %zu knob vectors\n", arts.size());
    int failures = 0;
    for(const Planned& pl : plan)
    {
        const Case& cs = *pl.cs;
        if(pl.emuSkipped)
        {
            continue;
        }
        if(pl.vectors.empty())
        {
            std::printf("%-4s %-46s no admitted vector\n", pl.dt.c_str(), cs.name);
            continue;
        }
        const Problem& p = pl.p;
        Buf x(pl.dt, static_cast<size_t>(spanOf(cs.n, cs.c, cs.in, p.xs)));
        Buf y(pl.dt, static_cast<size_t>(spanOf(cs.n, cs.k, cs.out(), p.ys)));
        Buf dw(pl.dt, static_cast<size_t>(p.wSpan));
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for(Buf* b : {&x, &y})
        {
            for(size_t i = 0; i < b->n; ++i)
            {
                b->set(i, u(rng) + (cs.floorOnly && b == &x ? FLOOR_X_OFFSET : 0.0f));
            }
        }
        if(cs.inf)
        {
            // x[0][3][0][4][5]: inside the image, reached by several taps and positions.
            x.set(static_cast<size_t>(3 * p.xs[1] + 4 * p.xs[3] + 5 * p.xs[4]),
                  std::numeric_limits<float>::infinity());
        }
        if(cs.special)
        {
            // dy -inf in the first output row and +inf at the last output position: the taps that
            // read padding rows above / below them are NaN (zero-padded products). x +inf at the
            // start of the last input row. (The row ring multiplies the positions of a row's last
            // chunk past the row, dy zero, as the original does: a non-finite x in the last
            // (S - 1) dw columns can make a NaN the reference does not have; GAPS K3-7.)
            const Dims3 o = cs.out();
            const float inf = std::numeric_limits<float>::infinity();
            const int64_t k1 = std::min<int64_t>(1, cs.k - 1), k2 = std::min<int64_t>(2, cs.k - 1);
            const int64_t c3 = std::min<int64_t>(3, cs.c - 1);
            y.set(static_cast<size_t>(k1 * p.ys[1] + (o[2] / 2) * p.ys[4]), -inf);
            y.set(static_cast<size_t>(k2 * p.ys[1] + (o[0] - 1) * p.ys[2] + (o[1] - 1) * p.ys[3]
                                      + (o[2] - 1) * p.ys[4]),
                  inf);
            x.set(static_cast<size_t>(c3 * p.xs[1] + (cs.in[0] - 1) * p.xs[2]
                                      + (cs.in[1] - 1) * p.xs[3]),
                  inf);
        }
        x.up();
        y.up();
        // gfx90a runs every f16 config on its MFMA atoms, which flush f16 subnormal inputs.
        const bool flush = c.target == "gfx90a" && pl.dt == "f16";
        std::vector<double> magnitude;
        const std::vector<double> ref
            = reference(cs, x, p.xs, y, p.ys, p.ws, p.wSpan, flush, &magnitude);
        const Dims3 o = cs.out();
        // A lane sums its split's positions in one f32 running sum (at one split, all of them): the
        // long-sequential-sum row (conv_wrw.test.json).
        const double tol = policy::tolerance(
            c.desc, "dot_seq", pl.dt, static_cast<long>(cs.n * o[0] * o[1] * o[2]));
        int caseFails = 0;
        double worst = 0;
        for(const auto& j : pl.vectors)
        {
            ++runs;
            ran.insert(j);
            const bool floor = nlohmann::json::parse(j)["loop"].get<int64_t>() == ACCURATE_LOOP;
            const int64_t maxSlabs
                = std::min<int64_t>(cs.splits, workOf(cs, nlohmann::json::parse(j)).steps);
            const auto slabBytes
                = static_cast<size_t>(cs.g * cs.taps() * cs.k / cs.g * (cs.c / cs.g))
                  * (floor ? 8 : 4);
            void* part = nullptr;
            HIP_OK(
                hipMalloc(&part, slabBytes * static_cast<size_t>(std::max<int64_t>(maxSlabs, 1))));
            const auto partBytes = slabBytes * static_cast<size_t>(std::max<int64_t>(maxSlabs, 1));
            HIP_OK(hipMemset(part, 0xff, partBytes)); // NaN: every partial must be written
            HIP_OK(hipMemset(dw.dev, 0x7f, dw.host.size())); // every dw element must be written
            int64_t splits = 0;
            const jitkcArtifact_t* art = arts.at(j);
            if(art == nullptr || !runPlan(c, art, j, p, pl.dt, x.dev, y.dev, part, dw.dev, &splits))
            {
                std::printf("%-4s %-46s %-36s FAIL (compile / check / launch)\n",
                            pl.dt.c_str(),
                            cs.name,
                            configName(j).c_str());
                ++caseFails;
                (void)hipFree(part);
                continue;
            }
            dw.down();
            std::vector<float> partials(partBytes / 4);
            HIP_OK(hipMemcpy(partials.data(), part, partBytes, hipMemcpyDeviceToHost));
            const std::vector<uint8_t> first = dw.host;
            const std::vector<float> firstPart = partials;
            // The repeat launch (bitwise determinism) is left out on the emulator, which runs the waves in one
            // fixed order: a race cannot show there.
            if(!emuCases())
            {
                HIP_OK(hipMemset(part, 0xff, partBytes));
                HIP_OK(hipMemset(dw.dev, 0x7f, dw.host.size()));
                runPlan(c, art, j, p, pl.dt, x.dev, y.dev, part, dw.dev, &splits);
                dw.down();
                HIP_OK(hipMemcpy(partials.data(), part, partBytes, hipMemcpyDeviceToHost));
            }
            (void)hipFree(part);
            const bool repeatable
                = first == dw.host
                  && std::memcmp(firstPart.data(), partials.data(), partBytes) == 0;
            // One split writes dw directly (no partials to sum).
            const int64_t sumBad = splits == 1 ? 0 : sumMismatches(dw, partials, splits, p, floor);
            std::string worstAt;
            const double err = maxError(dw, ref, p, &worstAt);
            worst = std::max(worst, err);
            // The accuracy floor: within its bound (floorError <= 1), not only the f32 tolerance.
            const double floorErr = floor ? floorError(dw, ref, magnitude, p, splits) : 0.0;
            if(!policy::ErrorBudget(tol).ok(err) || !repeatable || sumBad != 0 || floorErr > 1.0)
            {
                std::printf("%-4s %-46s %-36s splits %lld max err %.2e %s%s%s%sFAIL\n",
                            pl.dt.c_str(),
                            cs.name,
                            configName(j).c_str(),
                            static_cast<long long>(splits),
                            err,
                            worstAt.c_str(),
                            repeatable ? "" : "NOT REPEATABLE ",
                            sumBad == 0 ? "" : "NOT THE FIXED-ORDER SUM ",
                            floorErr <= 1.0 ? "" : "PAST THE ACCURACY FLOOR'S BOUND ");
                ++caseFails;
            }
        }
        std::printf("%-4s %-46s %3zu configs, max err %.2e %s\n",
                    pl.dt.c_str(),
                    cs.name,
                    pl.vectors.size(),
                    worst,
                    caseFails == 0 ? "PASS" : "FAIL");
        failures += caseFails;
    }
    for(const auto& [j, art] : arts)
    {
        jitkcArtifactDestroy(art);
    }
    return failures;
}

/// Tensors past 2^31 bytes, NCHW, 3x3 padding 1, zero except output rows r0 .. r0 + 3 of the last image (and the x
/// rows they read); the reference sums only those rows. Runs when the device has the memory (a skip is reported).
///   - three images of 16 x 8000 x 8000 (x and dy past element 2^31; each image within the buffer range): rows 100,
///     f16, one admitted config;
///   - one image of 16 x 8200 x 8200 (past 2^31 bytes: block-based buffers, pb 1): rows 8100 of every channel, so
///     the high channels' rows lie past byte 2^31 of the image; every admitted config of every dtype (the pb configs
///     only ever serve such images, so this is their coverage), in NCHW and in NHWC (NCHW f32: declined, 16 channels
///     pass 2^31 bytes);
///   - one image of 128 x 2200 x 2200, NCHW f32 (past 2^31 bytes; a block's 64 channels within): rows 2100. @p ran
///     collects the vectors run.
/// Returns failures; @p skipped is set when the device lacked the memory.
int runLarge(Ctx& c,
             const std::vector<std::string>& catalog,
             int& runs,
             std::set<std::string>& ran,
             const Case& cs,
             int64_t r0,
             const std::vector<std::string>& dtypes,
             bool everyConfig,
             bool& skipped)
{
    int failures = 0;
    skipped = false;
    for(const std::string& dt : dtypes)
    {
        const size_t eb = dt == "f32" ? 4 : 2;
        const int64_t vec = vecOf(dt);
        const Problem p{&cs,
                        stridesOf(cs.layout, cs.c, cs.in, vec),
                        stridesOf(cs.layout, cs.k, cs.out(), vec),
                        filterStrides(cs.wl, cs.c, cs.filter),
                        cs.k * cs.c * cs.taps()};
        const int64_t xN = spanOf(cs.n, cs.c, cs.in, p.xs);
        const int64_t yN = spanOf(cs.n, cs.k, cs.out(), p.ys);
        const auto need = static_cast<size_t>(xN + yN) * eb + (size_t{1} << 30);
        size_t freeBytes = 0;
        size_t total = 0;
        HIP_OK(hipMemGetInfo(&freeBytes, &total));
        if(freeBytes < need)
        {
            std::printf(
                "large (%s) %s: skipped (needs %zu MiB free)\n", cs.name, dt.c_str(), need >> 20);
            skipped = true;
            continue;
        }
        auto vectors = admitted(c, catalog, p, dt);
        // A channels-first block-based buffer spans the block's min(bc, C / G) channels of one image: when that
        // passes 2^31 bytes for the narrowest pb tile of the dtype (16 channels of an 8200 x 8200 f32 image), the
        // engine declines (other engines serve it).
        int64_t bcMin = std::numeric_limits<int64_t>::max();
        for(const auto& j : catalog)
        {
            const auto kj = nlohmann::json::parse(j);
            if(kj["pb"].get<int64_t>() == 1 && kj["dtype"].get<std::string>() == dt)
            {
                bcMin = std::min(bcMin, kj["tile"].get<int64_t>() / 1000000 % 1000);
            }
        }
        const int64_t channelWindow = (std::min(bcMin, cs.c / cs.g) - 1) * cs.in[0] * cs.in[1]
                                      * cs.in[2] * static_cast<int64_t>(eb);
        const bool windowFits = cs.layout != Layout::NCHW || channelWindow < (int64_t{1} << 31) - 1;
        if(!windowFits)
        {
            std::printf("large (%s) %s: %s\n",
                        cs.name,
                        dt.c_str(),
                        vectors.empty()
                            ? "declined (a block's channel window passes 2^31 bytes): PASS"
                            : "admitted though a block's channel window passes 2^31 bytes: FAIL");
            failures += vectors.empty() ? 0 : 1;
            continue;
        }
        if(vectors.empty())
        {
            std::printf("large (%s) %s: no admitted vector: FAIL\n", cs.name, dt.c_str());
            ++failures;
            continue;
        }
        if(!everyConfig)
        {
            vectors.resize(1);
        }
        const auto arts = compileAll(c.ctx, c.kern, c.target, vectors);
        void* xd = nullptr;
        void* yd = nullptr;
        HIP_OK(hipMalloc(&xd, static_cast<size_t>(xN) * eb));
        HIP_OK(hipMalloc(&yd, static_cast<size_t>(yN) * eb));
        HIP_OK(hipMemset(xd, 0, static_cast<size_t>(xN) * eb));
        HIP_OK(hipMemset(yd, 0, static_cast<size_t>(yN) * eb));
        const int64_t W = cs.in[2], rows = 4;
        Buf xr(dt, static_cast<size_t>(cs.c * rows * W));
        Buf yr(dt, static_cast<size_t>(cs.k * rows * W));
        std::mt19937 rng(5);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for(Buf* b : {&xr, &yr})
        {
            for(size_t i = 0; i < b->n; ++i)
            {
                b->set(i, u(rng));
            }
        }
        // Upload the nonzero rows: per channel row (NCHW), or the rows' whole [w][c] block (NHWC).
        const auto upload = [&](void* dev, const Buf& rowsOf, int64_t ch, const Strides5& st) {
            const int64_t base = (cs.n - 1) * st[0] + r0 * st[3];
            if(cs.layout == Layout::NCHW)
            {
                for(int64_t cc = 0; cc < ch; ++cc)
                {
                    HIP_OK(hipMemcpy(static_cast<uint8_t*>(dev)
                                         + (base + cc * st[1]) * static_cast<int64_t>(eb),
                                     &rowsOf.host[static_cast<size_t>(cc * rows * W) * eb],
                                     static_cast<size_t>(rows * W) * eb,
                                     hipMemcpyHostToDevice));
                }
                return;
            }
            std::vector<uint8_t> block(static_cast<size_t>(rows * W * ch) * eb);
            for(int64_t cc = 0; cc < ch; ++cc)
            {
                for(int64_t i = 0; i < rows * W; ++i)
                {
                    std::memcpy(&block[static_cast<size_t>(i * ch + cc) * eb],
                                &rowsOf.host[static_cast<size_t>(cc * rows * W + i) * eb],
                                eb);
                }
            }
            HIP_OK(hipMemcpy(static_cast<uint8_t*>(dev) + base * static_cast<int64_t>(eb),
                             block.data(),
                             block.size(),
                             hipMemcpyHostToDevice));
        };
        upload(xd, xr, cs.c, p.xs);
        upload(yd, yr, cs.k, p.ys);
        // The reference over the nonzero rows.
        std::vector<double> ref(static_cast<size_t>(cs.k * cs.c * 9), 0.0);
        for(int64_t k = 0; k < cs.k; ++k)
        {
            for(int64_t ch = 0; ch < cs.c; ++ch)
            {
                for(int64_t r = 0; r < 3; ++r)
                {
                    for(int64_t s = 0; s < 3; ++s)
                    {
                        double acc = 0;
                        for(int64_t oh = r0; oh < r0 + rows; ++oh)
                        {
                            const int64_t ih = oh - 1 + r;
                            if(ih < r0 || ih >= r0 + rows)
                            {
                                continue;
                            }
                            for(int64_t ow = 0; ow < W; ++ow)
                            {
                                const int64_t iw = ow - 1 + s;
                                if(iw < 0 || iw >= W)
                                {
                                    continue;
                                }
                                acc += static_cast<double>(yr.get(
                                           static_cast<size_t>((k * rows + oh - r0) * W + ow)))
                                       * xr.get(
                                           static_cast<size_t>((ch * rows + ih - r0) * W + iw));
                            }
                        }
                        ref[static_cast<size_t>(((k * cs.c + ch) * 3 + r) * 3 + s)] = acc;
                    }
                }
            }
        }
        // One running sum a lane over the row band: the long-sequential-sum row (conv_wrw.test.json).
        const double tol = policy::tolerance(c.desc, "dot_seq", dt, static_cast<long>(rows * W));
        Buf dw(dt, static_cast<size_t>(p.wSpan));
        for(const auto& j : vectors)
        {
            ++runs;
            ran.insert(j);
            const jitkcArtifact_t* art = arts.at(j);
            const int64_t splits0
                = std::min<int64_t>(cs.splits, workOf(cs, nlohmann::json::parse(j)).steps);
            // The accuracy floor's partials are f64.
            const bool floor = nlohmann::json::parse(j)["loop"].get<int64_t>() == ACCURATE_LOOP;
            const auto partBytes
                = static_cast<size_t>(splits0 * cs.taps() * cs.k * cs.c) * (floor ? 8 : 4);
            void* part = nullptr;
            HIP_OK(hipMalloc(&part, partBytes));
            HIP_OK(hipMemset(dw.dev, 0x7f, dw.host.size()));
            int64_t splits = 0;
            if(art == nullptr || !runPlan(c, art, j, p, dt, xd, yd, part, dw.dev, &splits))
            {
                std::printf("large (%s) %s %s: FAIL (compile / check / launch)\n",
                            cs.name,
                            dt.c_str(),
                            configName(j).c_str());
                ++failures;
                (void)hipFree(part);
                continue;
            }
            (void)hipFree(part);
            dw.down();
            double err = 0;
            for(int64_t k = 0; k < cs.k; ++k)
            {
                for(int64_t ch = 0; ch < cs.c; ++ch)
                {
                    for(int64_t r = 0; r < 3; ++r)
                    {
                        for(int64_t s = 0; s < 3; ++s)
                        {
                            const double g = dw.get(
                                static_cast<size_t>(k * p.ws[0] + ch * p.ws[1] + r * p.ws[3] + s));
                            const double want
                                = ref[static_cast<size_t>(((k * cs.c + ch) * 3 + r) * 3 + s)];
                            err = std::isfinite(g) ? std::max(err,
                                                              std::fabs(g - want)
                                                                  / std::max(1.0, std::fabs(want)))
                                                   : std::numeric_limits<double>::infinity();
                        }
                    }
                }
            }
            const bool ok = policy::ErrorBudget(tol).ok(err);
            std::printf("large (%s) %s %-36s splits %lld max err %.2e %s\n",
                        cs.name,
                        dt.c_str(),
                        configName(j).c_str(),
                        static_cast<long long>(splits),
                        err,
                        ok ? "PASS" : "FAIL");
            failures += ok ? 0 : 1;
        }
        (void)hipFree(xd);
        (void)hipFree(yd);
        for(const auto& [j, a] : arts)
        {
            jitkcArtifactDestroy(a);
        }
    }
    return failures;
}

/// The TF32-class sibling's cases: of each class of its catalog (ringCases), a wide twin (256 input channels, 64
/// output channels or 68 for align 2, one image, a filter depth that makes 9 taps or more: what gfx942 / gfx950 /
/// gfx11 / gfx12 / gfx1250 admit) and a small-C twin (4 input channels, 32 output: what the wave32 targets admit).
std::vector<Case> tf32Cases(const std::vector<std::string>& catalog)
{
    static std::deque<std::string> names;
    std::vector<Case> out;
    for(const Case& base : ringCases(catalog))
    {
        if(base.special)
        {
            continue;
        }
        const bool smallC = base.c == 5; // the small-C rows' class (loop 6)
        if(!smallC)
        {
            Case wide = base;
            names.emplace_back(std::string(base.name) + ", three-bf16 wide");
            wide.name = names.back().c_str();
            wide.n = 1;
            wide.c = 256;
            wide.k = base.k == 45 ? 68 : 64;
            const int64_t taps = base.filter[1] * base.filter[2];
            if(taps < 9)
            {
                wide.filter[0] = (9 + taps - 1) / taps;
                wide.in[0] = wide.filter[0] + 1;
            }
            out.push_back(wide);
            // A long-reduction twin (96 x 96 output positions a depth tap): gfx12's 16-bit WMMA rounds C +
            // sum(products) toward -inf, so without the loops' alternating accumulation sign (k3.alt) nearly every
            // dw here lies below the exact sum (each dw is about 10^4 three-bf16 product triples). Checked: the share
            // of dw below the reference stays within [1/4, 3/4].
            Case longer = wide;
            names.emplace_back(std::string(base.name) + ", three-bf16 long");
            longer.name = names.back().c_str();
            longer.in[1] = 96 * wide.stride[1];
            longer.in[2] = 96 * wide.stride[2];
            longer.balanced = true;
            if(!emuCases()) // the emulator: too slow for it, and gfx1250 has no such rounding
            {
                out.push_back(longer);
            }
        }
        Case small = base;
        names.emplace_back(std::string(base.name) + ", three-bf16 small-C");
        small.name = names.back().c_str();
        small.c = 4;
        small.k = 32;
        out.push_back(small);
    }
    return out;
}

/// conv_tf32_split over x and dy into their bf16 copies (x [hi | hi' | lo], dy [hi | lo | hi'], images outermost).
bool splitCopies(const Ctx& c, const Case& cs, const Buf& x, const Buf& y, void* xs, void* ys)
{
    jitkcArgs_t* a = nullptr;
    jitkcArgsCreate(&a);
    const Args args(a);
    const std::pair<const char*, int64_t> ints[] = {{"a_outer", 1},
                                                    {"a_groups", 1},
                                                    {"a_cg", cs.n},
                                                    {"a_inner", static_cast<int64_t>(x.n) / cs.n},
                                                    {"a_pattern", 24},
                                                    {"b_outer", 1},
                                                    {"b_groups", 1},
                                                    {"b_cg", cs.n},
                                                    {"b_inner", static_cast<int64_t>(y.n) / cs.n},
                                                    {"b_pattern", 36}};
    for(const auto& [n, v] : ints)
    {
        jitkcArgsSetInt(a, n, v);
    }
    jitkcArgsSetPtr(a, "a_src", x.dev);
    jitkcArgsSetPtr(a, "a_dst", xs);
    jitkcArgsSetPtr(a, "b_src", y.dev);
    jitkcArgsSetPtr(a, "b_dst", ys);
    return launch(c.split, args.get());
}

/// Every TF32-class vector the target admits, on its cases (f32 data, packed NCHW / NHWC).
int runTf32(Ctx& c, const std::vector<std::string>& catalog, int& runs, std::set<std::string>& ran)
{
    struct Planned
    {
        Case cs;
        Case copies; // the main launch's problem: 3 N images
        std::vector<std::string> vectors;
    };
    std::vector<Planned> plan;
    std::set<std::string> unique;
    for(const Case& cs : tf32Cases(catalog))
    {
        Planned pl{cs, cs, {}};
        pl.copies.n = 3 * cs.n;
        const Problem p3{&pl.copies,
                         stridesOf(cs.layout, cs.c, cs.in, 8),
                         stridesOf(cs.layout, cs.k, cs.out(), 8),
                         filterStrides(cs.wl, cs.c / cs.g, cs.filter),
                         cs.k * (cs.c / cs.g) * cs.taps()};
        for(const auto& j : catalog)
        {
            const auto kj = nlohmann::json::parse(j);
            const Work work = workOf(pl.copies, kj);
            const int64_t want = std::max<int64_t>(1, std::min(work.steps, cs.splits));
            // The direct loop (5) walks its own pieces (directWorkOf), as runPlan launches it.
            const Args a = mainArgs(p3,
                                    work,
                                    work.sps > 0 ? work.sps : (work.steps + want - 1) / want,
                                    nullptr,
                                    nullptr,
                                    nullptr);
            const auto kn = knobsOf(c.tf32, j);
            if(kn
               && jitkcKernelCheckArgs(c.tf32, kn.get(), c.target.c_str(), a.get(), nullptr)
                      == JITKC_STATUS_SUCCESS)
            {
                pl.vectors.push_back(j);
            }
        }
        unique.insert(pl.vectors.begin(), pl.vectors.end());
        plan.push_back(std::move(pl));
    }
    const auto arts = compileAll(
        c.ctx, c.tf32, c.target, std::vector<std::string>(unique.begin(), unique.end()));
    std::printf("three-bf16: compiled %zu knob vectors\n", arts.size());
    int failures = 0;
    size_t wideAdmitted
        = 0; // the configs that admitted the class's wide twin (planned just before its long twin)
    for(Planned& pl : plan)
    {
        const Case& cs = pl.cs;
        if(!cs.balanced)
        {
            wideAdmitted = pl.vectors.size();
        }
        if(pl.vectors.empty())
        {
            // A long twin no config admits would pass the sign-balance check unseen: a failure where its wide twin
            // ran (the same class, a longer reduction), else nothing of the class runs on this target.
            const bool unchecked = cs.balanced && wideAdmitted > 0;
            std::printf("tf32 %-52s no admitted vector%s\n", cs.name, unchecked ? ": FAIL" : "");
            failures += unchecked ? 1 : 0;
            continue;
        }
        const Problem p{&cs,
                        stridesOf(cs.layout, cs.c, cs.in, 8),
                        stridesOf(cs.layout, cs.k, cs.out(), 8),
                        filterStrides(cs.wl, cs.c / cs.g, cs.filter),
                        cs.k * (cs.c / cs.g) * cs.taps()};
        const Problem p3{&pl.copies, p.xs, p.ys, p.ws, p.wSpan};
        Buf x("f32", static_cast<size_t>(spanOf(cs.n, cs.c, cs.in, p.xs)));
        Buf y("f32", static_cast<size_t>(spanOf(cs.n, cs.k, cs.out(), p.ys)));
        Buf dw("f32", static_cast<size_t>(p.wSpan));
        std::mt19937 rng(13);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for(Buf* b : {&x, &y})
        {
            for(size_t i = 0; i < b->n; ++i)
            {
                b->set(i, u(rng));
            }
        }
        x.up();
        y.up();
        void* xs = nullptr;
        void* ys = nullptr;
        HIP_OK(hipMalloc(&xs, x.n * 3 * 2));
        HIP_OK(hipMalloc(&ys, y.n * 3 * 2));
        std::vector<double> magnitude;
        const std::vector<double> ref
            = reference(cs, x, p.xs, y, p.ys, p.ws, p.wSpan, false, &magnitude);
        const Dims3 o = cs.out();
        const double tol = policy::tolerance(
            c.desc, "dot_seq", "f32", static_cast<long>(3 * cs.n * o[0] * o[1] * o[2]));
        int caseFails = 0;
        double worst = 0;
        int64_t caseBelow = 0;
        int64_t caseAbove = 0;
        if(!splitCopies(c, cs, x, y, xs, ys))
        {
            std::printf("tf32 %-52s FAIL (split)\n", cs.name);
            ++failures;
            (void)hipFree(xs);
            (void)hipFree(ys);
            continue;
        }
        for(const auto& j : pl.vectors)
        {
            ++runs;
            ran.insert(j);
            const int64_t maxSlabs
                = std::min<int64_t>(cs.splits, workOf(pl.copies, nlohmann::json::parse(j)).steps);
            const auto partBytes = static_cast<size_t>(cs.taps() * cs.k * (cs.c / cs.g)) * 4
                                   * static_cast<size_t>(std::max<int64_t>(maxSlabs, 1));
            void* part = nullptr;
            HIP_OK(hipMalloc(&part, partBytes));
            HIP_OK(hipMemset(part, 0xff, partBytes));
            HIP_OK(hipMemset(dw.dev, 0x7f, dw.host.size()));
            int64_t splits = 0;
            const jitkcArtifact_t* art = arts.at(j);
            if(art == nullptr || !runPlan(c, art, j, p3, "f32", xs, ys, part, dw.dev, &splits))
            {
                std::printf("tf32 %-52s %-36s FAIL (compile / check / launch)\n",
                            cs.name,
                            configName(j).c_str());
                ++caseFails;
                (void)hipFree(part);
                continue;
            }
            dw.down();
            std::vector<float> partials(partBytes / 4);
            HIP_OK(hipMemcpy(partials.data(), part, partBytes, hipMemcpyDeviceToHost));
            const std::vector<uint8_t> first = dw.host;
            HIP_OK(hipMemset(dw.dev, 0x7f, dw.host.size()));
            runPlan(c, art, j, p3, "f32", xs, ys, part, dw.dev, &splits);
            dw.down();
            (void)hipFree(part);
            const bool repeatable = first == dw.host;
            const int64_t sumBad = splits == 1 ? 0 : sumMismatches(dw, partials, splits, p3);
            // The f32 tolerance relative to max(1, |ref|), plus the three-bf16 products' 3e-5 sum |dy x|.
            double err = 0;
            int64_t below = 0;
            int64_t above = 0;
            for(size_t i = 0; i < ref.size(); ++i)
            {
                if(magnitude[i] == 0.0 && ref[i] == 0.0)
                {
                    continue; // not a dw element (a gap of dw's strides) or no product
                }
                const double bound = tol * std::max(1.0, std::fabs(ref[i])) + 3e-5 * magnitude[i];
                const double g = dw.get(i);
                err = std::max(err,
                               std::isfinite(g) ? std::fabs(g - ref[i]) / bound
                                                : std::numeric_limits<double>::infinity());
                below += g < ref[i] ? 1 : 0;
                above += g > ref[i] ? 1 : 0;
            }
            worst = std::max(worst, err);
            caseBelow += below;
            caseAbove += above;
            // A one-sided error (a directed rounding the reduction carries along) shows as most dw on one side.
            const bool oneSided
                = cs.balanced && below + above >= 1000 && (below > 3 * above || above > 3 * below);
            if(err > 1.0 || !repeatable || sumBad != 0 || oneSided)
            {
                std::printf("tf32 %-52s %-36s splits %lld err/bound %.2f %s%s%sFAIL\n",
                            cs.name,
                            configName(j).c_str(),
                            static_cast<long long>(splits),
                            err,
                            repeatable ? "" : "NOT REPEATABLE ",
                            sumBad == 0 ? "" : "NOT THE FIXED-ORDER SUM ",
                            oneSided ? "ONE-SIDED " : "");
                if(oneSided)
                {
                    std::printf("  dw below the reference %lld, above %lld\n",
                                static_cast<long long>(below),
                                static_cast<long long>(above));
                }
                ++caseFails;
            }
        }
        (void)hipFree(xs);
        (void)hipFree(ys);
        std::printf("tf32 %-52s %3zu configs, max err/bound %.2f %s\n",
                    cs.name,
                    pl.vectors.size(),
                    worst,
                    caseFails == 0 ? "PASS" : "FAIL");
        if(cs.balanced)
        {
            // Over every config of the case: the share of dw below the reference (one-sided: near 1 or 0).
            const int64_t sided = caseBelow + caseAbove;
            std::printf("tf32 %-52s sign balance: below %lld, above %lld, share below %.3f\n",
                        cs.name,
                        static_cast<long long>(caseBelow),
                        static_cast<long long>(caseAbove),
                        sided > 0 ? static_cast<double>(caseBelow) / static_cast<double>(sided)
                                  : 0.0);
        }
        failures += caseFails;
    }
    for(const auto& [j, art] : arts)
    {
        jitkcArtifactDestroy(art);
    }
    return failures;
}

/// A width fold (the provider's wrwFoldOf): the folded case the main launch runs and the fold reduce's geometry.
struct Fold
{
    Case
        folded; // s C channels, unit width stride, filter width fw, padding pre, width U; cross-correlation
    bool staged = false; // channels-first: conv_wrw_fold_x stages x first
    int64_t s = 0, shift = 0, fw = 0, pre = 0, pad = 0, reach = 0;
};

Fold foldOf(const Case& cs, int64_t vec)
{
    const auto up = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
    Fold f;
    f.staged = cs.layout == Layout::NCHW;
    f.s = cs.stride[2];
    const int64_t p = cs.pre[2];
    f.shift = f.staged ? p % f.s : 0;
    f.reach = f.staged ? up(cs.in[2] + f.shift, f.s) : cs.in[2] / f.s;
    f.pre = f.staged ? (p - f.shift) / f.s : up(p, f.s);
    f.fw = f.staged ? cs.filter[2] / f.s : up(cs.filter[2] - p, f.s) + f.pre;
    f.pad = p - f.shift;
    f.folded = cs;
    Case& v = f.folded;
    v.c = cs.c * f.s;
    v.in[2] = f.staged ? up(f.reach, vec) * vec : f.reach;
    v.filter[2] = f.fw;
    v.stride[2] = 1;
    v.dil[2] = 1;
    v.pre[2] = f.pre;
    v.post[2] = cs.out()[2] - v.in[2] - f.pre + f.fw
                - 1; // the graph's dy width (negative past the reach)
    v.flip = false;
    return f;
}

/// The width fold's cases (patchify layers and padded strided widths): f32, f16 and bf16 each.
std::vector<Case> foldCases()
{
    const auto nchw = Layout::NCHW;
    const auto nhwc = Layout::NHWC;
    return {make("fold patchify 4x4 s4, NCHW",
                 2,
                 3,
                 64,
                 1,
                 {1, 32, 32},
                 {1, 4, 4},
                 ZERO,
                 ZERO,
                 {1, 4, 4},
                 ONE,
                 nchw),
            make("fold patchify 16x16 s16, NCHW",
                 2,
                 3,
                 64,
                 1,
                 {1, 64, 64},
                 {1, 16, 16},
                 ZERO,
                 ZERO,
                 {1, 16, 16},
                 ONE,
                 nchw),
            make("fold patchify 16x16 s16, NHWC, K T R S C dw",
                 2,
                 3,
                 64,
                 1,
                 {1, 64, 64},
                 {1, 16, 16},
                 ZERO,
                 ZERO,
                 {1, 16, 16},
                 ONE,
                 nhwc,
                 FilterLayout::KTRSC),
            make("fold 2x4 s2x2 width padding 1 (shift 1), NCHW, convolution",
                 2,
                 5,
                 32,
                 1,
                 {1, 10, 13},
                 {1, 2, 4},
                 {0, 0, 1},
                 {0, 0, 1},
                 {1, 2, 2},
                 ONE,
                 nchw,
                 FilterLayout::KCTRS,
                 true),
            make("fold 3x4 s1x2 padding 1 (taps dropped), NHWC",
                 2,
                 8,
                 32,
                 1,
                 {1, 8, 12},
                 {1, 3, 4},
                 {0, 1, 1},
                 {0, 1, 1},
                 {1, 1, 2},
                 ONE,
                 nhwc)};
}

/// dw equals the fixed-order sum of the folded partials (groups 4), each folded element at its dw tap, rounded once.
int64_t foldSumMismatches(const Buf& dw,
                          const std::vector<float>& partials,
                          int64_t splits,
                          const Case& cs,
                          const Fold& f,
                          const Strides5& ws)
{
    const Case& v = f.folded;
    const int64_t outer = cs.filter[0] * cs.filter[1];
    const int64_t taps = outer * f.fw;
    const int64_t slab = taps * v.k * v.c;
    int64_t bad = 0;
    for(int64_t tap = 0; tap < taps; ++tap)
    {
        const int64_t tau = tap % f.fw, o = tap / f.fw;
        for(int64_t k = 0; k < v.k; ++k)
        {
            for(int64_t cf = 0; cf < v.c; ++cf)
            {
                const int64_t j = cf / cs.c, c = cf - j * cs.c;
                const int64_t it = (tau - f.pre) * f.s + j + f.pad;
                if(it < 0 || it >= cs.filter[2])
                {
                    continue;
                }
                const int64_t flat = o * cs.filter[2] + it;
                const int64_t wt = cs.flip ? cs.taps() - 1 - flat : flat;
                std::array<float, 4> part{0.0f, 0.0f, 0.0f, 0.0f};
                for(int64_t z = 0; z < splits; ++z)
                {
                    part[static_cast<size_t>(z % 4)]
                        += partials[static_cast<size_t>(z * slab + (tap * v.k + k) * v.c + cf)];
                }
                const float sum = ((part[0] + part[1]) + part[2]) + part[3];
                const int64_t t = wt / (cs.filter[1] * cs.filter[2]);
                const int64_t r = wt / cs.filter[2] % cs.filter[1];
                const int64_t sc = wt % cs.filter[2];
                const auto i = static_cast<size_t>(k * ws[0] + c * ws[1] + t * ws[2] + r * ws[3]
                                                   + sc * ws[4]);
                if(dw.dt == "f32")
                {
                    uint32_t a = 0;
                    uint32_t b = 0;
                    std::memcpy(&a, &sum, 4);
                    std::memcpy(&b, &dw.host[i * 4], 4);
                    bad += a != b ? 1 : 0;
                }
                else
                {
                    uint16_t b = 0;
                    std::memcpy(&b, &dw.host[i * 2], 2);
                    bad += toBits(sum, dw.dt) != b ? 1 : 0;
                }
            }
        }
    }
    return bad;
}

/// Every row-loop vector of unit width stride the target admits on each fold case's folded problem, run as the
/// engine plans it: conv_wrw_fold_x (channels-first), the main kernel on the folded problem (partials at every split
/// count), conv_wrw_reduce_fold; against the graph's reference, bitwise the fixed-order sum, relaunched bit for bit.
int runFold(Ctx& c, const std::vector<std::string>& catalog, int& runs, std::set<std::string>& ran)
{
    int failures = 0;
    for(const Case& cs : foldCases())
    {
        for(const std::string dt : {"f32", "f16", "bf16"})
        {
            const Fold f = foldOf(cs, vecOf(dt));
            const Case& v = f.folded;
            const Strides5 xs = stridesOf(cs.layout, cs.c, cs.in, 8);
            const Strides5 ys = stridesOf(cs.layout, cs.k, cs.out(), 8);
            const Strides5 ws = filterStrides(cs.wl, cs.c, cs.filter);
            Strides5 vxs = stridesOf(cs.layout, v.c, v.in, 8);
            if(!f.staged)
            {
                vxs = xs;
                vxs[4] = v.c; // channels-last x in place: s C elements a folded position
            }
            const Problem pv{
                &v, vxs, ys, filterStrides(cs.wl, v.c, v.filter), v.k * v.c * v.taps()};
            std::vector<std::string> vectors;
            for(const auto& j : admitted(c, catalog, pv, dt))
            {
                const auto kj = nlohmann::json::parse(j);
                // The planner's fold vectors (wrwFoldFor): the row loops of unit width stride but the direct loop
                // (5), which never runs a folded problem; its own classes run the same shapes unfolded
                // (ringCases: one column block, uneven segments).
                const int64_t loop = kj["loop"].get<int64_t>();
                if(loop < 8 && loop != 5 && kj["sw"].get<int64_t>() == 1)
                {
                    vectors.push_back(j);
                }
            }
            if(vectors.empty())
            {
                std::printf("fold %-56s %-4s no admitted vector\n", cs.name, dt.c_str());
                continue;
            }
            if(emuCases())
            {
                vectors.resize(1); // the emulator: one vector a case
            }
            const auto arts = compileAll(c.ctx, c.kern, c.target, vectors);
            Buf x(dt, static_cast<size_t>(spanOf(cs.n, cs.c, cs.in, xs)));
            Buf y(dt, static_cast<size_t>(spanOf(cs.n, cs.k, cs.out(), ys)));
            Buf dw(dt, static_cast<size_t>(cs.k * cs.c * cs.taps()));
            std::mt19937 rng(17);
            std::uniform_real_distribution<float> u(-1.f, 1.f);
            for(Buf* b : {&x, &y})
            {
                for(size_t i = 0; i < b->n; ++i)
                {
                    b->set(i, u(rng));
                }
            }
            x.up();
            y.up();
            const bool flush = c.target == "gfx90a" && dt == "f16";
            const Problem pg{&cs, xs, ys, ws, static_cast<int64_t>(dw.n)};
            const std::vector<double> ref = reference(cs, x, xs, y, ys, ws, pg.wSpan, flush);
            const Dims3 o = cs.out();
            const double tol = policy::tolerance(
                c.desc, "dot_seq", dt, static_cast<long>(cs.n * o[0] * o[1] * o[2]));
            void* xf = nullptr;
            const size_t xfBytes
                = static_cast<size_t>(cs.n * v.c * v.in[0] * v.in[1] * v.in[2]) * x.esz();
            if(f.staged)
            {
                HIP_OK(hipMalloc(&xf, xfBytes));
            }
            int caseFails = 0;
            double worst = 0;
            for(const auto& j : vectors)
            {
                ++runs;
                ran.insert(j);
                const auto kj = nlohmann::json::parse(j);
                const Work work = workOf(v, kj);
                const int64_t want = std::max<int64_t>(1, std::min(work.steps, cs.splits));
                const int64_t sps = (work.steps + want - 1) / want;
                const int64_t splits = (work.steps + sps - 1) / sps;
                const auto partBytes = static_cast<size_t>(splits * v.taps() * v.k * v.c) * 4;
                void* part = nullptr;
                HIP_OK(hipMalloc(&part, partBytes));
                const auto run = [&] {
                    HIP_OK(hipMemset(part, 0xff, partBytes)); // NaN: every partial must be written
                    HIP_OK(hipMemset(
                        dw.dev, 0x7f, dw.host.size())); // every dw element must be written
                    if(f.staged)
                    {
                        HIP_OK(
                            hipMemset(xf, 0x7f, xfBytes)); // every staged element must be written
                        jitkcArgs_t* a = nullptr;
                        jitkcArgsCreate(&a);
                        const Args sa(a);
                        const std::pair<const char*, int64_t> ints[]
                            = {{"rows", cs.n * cs.c * cs.in[0] * cs.in[1]},
                               {"planes_c", cs.c * cs.in[0] * cs.in[1]},
                               {"W", cs.in[2]},
                               {"U", v.in[2]},
                               {"s", f.s},
                               {"shift", f.shift}};
                        for(const auto& [n, val] : ints)
                        {
                            jitkcArgsSetInt(a, n, val);
                        }
                        jitkcArgsSetPtr(a, "x", x.dev);
                        jitkcArgsSetPtr(a, "xf", xf);
                        if(!launch(c.foldX.at(dt), a))
                        {
                            return false;
                        }
                    }
                    const Args ma = mainArgs(
                        pv, work, sps, f.staged ? xf : x.dev, y.dev, part, dw.dev, false);
                    jitkcArgs_t* r = nullptr;
                    jitkcArgsCreate(&r);
                    const Args ra(r);
                    const std::pair<const char*, int64_t> rints[] = {{"kg", v.k},
                                                                     {"cf", v.c},
                                                                     {"C", cs.c},
                                                                     {"T", cs.filter[0]},
                                                                     {"R", cs.filter[1]},
                                                                     {"S", cs.filter[2]},
                                                                     {"fw", f.fw},
                                                                     {"fs", f.s},
                                                                     {"pre", f.pre},
                                                                     {"pad", f.pad},
                                                                     {"flip", cs.flip ? 1 : 0},
                                                                     {"splits", splits},
                                                                     {"slab", v.taps() * v.k * v.c},
                                                                     {"w_sk", ws[0]},
                                                                     {"w_sc", ws[1]},
                                                                     {"w_sd", ws[2]},
                                                                     {"w_sh", ws[3]},
                                                                     {"w_sw", ws[4]}};
                    for(const auto& [n, val] : rints)
                    {
                        jitkcArgsSetInt(r, n, val);
                    }
                    jitkcArgsSetPtr(r, "partial", part);
                    jitkcArgsSetPtr(r, "grad_w", dw.dev);
                    const jitkcArtifact_t* art = arts.at(j);
                    return art != nullptr && launch(art, ma.get())
                           && launch(c.foldReduce.at(dt), r);
                };
                if(!run())
                {
                    std::printf("fold %-56s %-4s %-36s FAIL (compile / check / launch)\n",
                                cs.name,
                                dt.c_str(),
                                configName(j).c_str());
                    ++caseFails;
                    (void)hipFree(part);
                    continue;
                }
                dw.down();
                std::vector<float> partials(partBytes / 4);
                HIP_OK(hipMemcpy(partials.data(), part, partBytes, hipMemcpyDeviceToHost));
                const std::vector<uint8_t> first = dw.host;
                run();
                dw.down();
                (void)hipFree(part);
                const bool repeatable = first == dw.host;
                const int64_t sumBad = foldSumMismatches(dw, partials, splits, cs, f, ws);
                const double err = maxError(dw, ref, pg);
                worst = std::max(worst, err);
                if(err > tol || !repeatable || sumBad != 0)
                {
                    std::printf("fold %-56s %-4s %-36s splits %lld err %.3g (tol %.3g) %s%sFAIL\n",
                                cs.name,
                                dt.c_str(),
                                configName(j).c_str(),
                                static_cast<long long>(splits),
                                err,
                                tol,
                                repeatable ? "" : "NOT REPEATABLE ",
                                sumBad == 0 ? "" : "NOT THE FIXED-ORDER SUM ");
                    ++caseFails;
                }
            }
            (void)hipFree(xf);
            for(const auto& [j, art] : arts)
            {
                jitkcArtifactDestroy(art);
            }
            std::printf("fold %-56s %-4s %3zu configs, max err %.3g %s\n",
                        cs.name,
                        dt.c_str(),
                        vectors.size(),
                        worst,
                        caseFails == 0 ? "PASS" : "FAIL");
            failures += caseFails;
        }
    }
    return failures;
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    Ctx c{};
    c.desc = root + "/wrw/kernels/conv_wrw/conv_wrw.jitkcd.json";
    c.target = target;
    const std::string rdesc
        = root + "/common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json";
    const std::string tdesc
        = root + "/wrw/kernels/conv_wrw_reduce_tile/conv_wrw_reduce_tile.jitkcd.json";
    const std::string ddesc
        = root + "/wrw/kernels/conv_wrw_reduce_deep/conv_wrw_reduce_deep.jitkcd.json";
    const std::string adesc
        = root + "/wrw/kernels/conv_wrw_reduce_accurate/conv_wrw_reduce_accurate.jitkcd.json";
    c.tf32Desc = root + "/wrw/kernels/conv_wrw/conv_wrw_tf32.jitkcd.json";
    const std::string sdesc = root + "/common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json";
    const std::string fxdesc = root + "/wrw/kernels/conv_wrw_fold_x/conv_wrw_fold_x.jitkcd.json";
    const std::string frdesc
        = root + "/wrw/kernels/conv_wrw_reduce_fold/conv_wrw_reduce_fold.jitkcd.json";
    jitkcKernel_t* sk = nullptr;
    jitkcKernel_t* fxk = nullptr;
    jitkcKernel_t* frk = nullptr;
    jitkcContextOptions_t copts{};
    copts.structSize = sizeof copts;
    copts.workerPoolSize = std::max(2u, std::min(16u, std::thread::hardware_concurrency() / 2));
    jitkcContextCreate(&copts, &c.ctx);
    jitkcDiag_t* d = nullptr;
    jitkcKernel_t* rk = nullptr;
    jitkcKernel_t* tk = nullptr;
    jitkcKernel_t* dk = nullptr;
    jitkcKernel_t* ak = nullptr;
    if(jitkcKernelLoadFile(c.ctx, c.desc.c_str(), &c.kern, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(c.ctx, rdesc.c_str(), &rk, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(c.ctx, tdesc.c_str(), &tk, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(c.ctx, ddesc.c_str(), &dk, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(c.ctx, adesc.c_str(), &ak, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(c.ctx, c.tf32Desc.c_str(), &c.tf32, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(c.ctx, sdesc.c_str(), &sk, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(c.ctx, fxdesc.c_str(), &fxk, &d) != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(c.ctx, frdesc.c_str(), &frk, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    for(const std::string dt : {"f32", "f16", "bf16"})
    {
        const auto r = compileAll(
            c.ctx, rk, target, {R"({"otype":")" + dt + R"(","groups":4,"blend":false})"});
        c.reduce[dt] = r.begin()->second;
        if(c.reduce[dt] == nullptr)
        {
            std::printf("reduce %s: compile FAIL\n", dt.c_str());
            return 1;
        }
        const auto rt = compileAll(c.ctx, tk, target, {R"({"dtype":")" + dt + R"("})"});
        c.tile[dt] = rt.begin()->second;
        if(c.tile[dt] == nullptr)
        {
            std::printf("tile reduce %s: compile FAIL\n", dt.c_str());
            return 1;
        }
        c.foldX[dt]
            = compileAll(c.ctx, fxk, target, {R"({"dtype":")" + dt + R"("})"}).begin()->second;
        c.foldReduce[dt]
            = compileAll(c.ctx, frk, target, {R"({"dtype":")" + dt + R"(","quads":64})"})
                  .begin()
                  ->second;
        if(c.foldX[dt] == nullptr || c.foldReduce[dt] == nullptr)
        {
            std::printf("width fold %s: compile FAIL\n", dt.c_str());
            return 1;
        }
        for(const int q : {16, 32, 64})
        {
            const auto rq
                = compileAll(c.ctx,
                             dk,
                             target,
                             {R"({"dtype":")" + dt + R"(","quads":)" + std::to_string(q) + "}"});
            const std::string key = dt + "/" + std::to_string(q);
            c.deep[key] = rq.begin()->second;
            if(c.deep[key] == nullptr)
            {
                std::printf("deep reduce %s: compile FAIL\n", key.c_str());
                return 1;
            }
        }
    }
    c.accurate = compileAll(c.ctx, ak, target, {"{}"}).begin()->second;
    if(c.accurate == nullptr)
    {
        std::printf("accurate reduce: compile FAIL\n");
        return 1;
    }
    const auto tf32Catalog = catalogOn(c.tf32, c.tf32Desc, target);
    if(!tf32Catalog.empty())
    {
        c.split = compileAll(c.ctx, sk, target, {"{}"}).begin()->second;
        if(c.split == nullptr)
        {
            std::printf("three-bf16 split: compile FAIL\n");
            return 1;
        }
    }
    const auto catalog = catalogOn(c.kern, c.desc, target);
    std::printf("catalog on %s: %zu knob vectors\n", target.c_str(), catalog.size());
    if(catalog.empty())
    {
        std::printf("skipped: no conv_wrw vector on %s\n", target.c_str());
        return SKIP_EXIT;
    }
    int runs = 0;
    std::set<std::string> ran;
    // On the emulator every vector a case admits counts as covered (emuSelect runs one of each class), and the
    // tensors past 2^31 bytes do not run: each reduces over a whole image of 2^26 positions or more.
    const bool emu = emuCases();
    std::set<std::string> admittedAny;
    int failures = runCases(c, catalog, runs, ran, admittedAny);
    // The width fold (patchify layers): staging, the folded problem's vectors, the fold reduce.
    failures += runFold(c, catalog, runs, ran);
    const Case images = make("x, dy past element 2^31 (three images)",
                             3,
                             16,
                             16,
                             1,
                             {1, 8000, 8000},
                             {1, 3, 3},
                             {0, 1, 1},
                             {0, 1, 1},
                             ONE,
                             ONE,
                             Layout::NCHW,
                             FilterLayout::KCTRS,
                             false,
                             512);
    const Case image = make("one image past 2^31 bytes (pb)",
                            1,
                            16,
                            16,
                            1,
                            {1, 8200, 8200},
                            {1, 3, 3},
                            {0, 1, 1},
                            {0, 1, 1},
                            ONE,
                            ONE,
                            Layout::NCHW,
                            FilterLayout::KCTRS,
                            false,
                            512);
    bool skippedImages = emu;
    bool skippedImage = emu;
    if(emu)
    {
        std::printf("large: skipped on the emulator (a whole image past 2^31 bytes a run)\n");
    }
    else
    {
        failures += runLarge(c, catalog, runs, ran, images, 100, {"f16"}, false, skippedImages);
        failures += runLarge(
            c, catalog, runs, ran, image, 8100, {"f32", "f16", "bf16"}, true, skippedImage);
    }
    const Case wide = make("one image past 2^31 bytes (pb), 128 channels",
                           1,
                           128,
                           16,
                           1,
                           {1, 2200, 2200},
                           {1, 3, 3},
                           {0, 1, 1},
                           {0, 1, 1},
                           ONE,
                           ONE,
                           Layout::NCHW,
                           FilterLayout::KCTRS,
                           false,
                           512);
    bool skippedWide = emu;
    failures += emu ? 0 : runLarge(c, catalog, runs, ran, wide, 2100, {"f32"}, true, skippedWide);
    skippedImage = skippedImage || skippedWide;
    Case imageCl = image;
    imageCl.name = "one image past 2^31 bytes (pb), NHWC";
    imageCl.layout = Layout::NHWC;
    bool skippedImageCl = emu;
    failures += emu ? 0
                    : runLarge(c,
                               catalog,
                               runs,
                               ran,
                               imageCl,
                               8100,
                               {"f32", "f16", "bf16"},
                               true,
                               skippedImageCl);
    skippedImage = skippedImage || skippedImageCl;
    // The TF32-class sibling's catalog (conv_wrw_tf32), every vector on its cases.
    std::set<std::string> ranTf32;
    if(!tf32Catalog.empty())
    {
        std::printf(
            "three-bf16 catalog on %s: %zu knob vectors\n", target.c_str(), tf32Catalog.size());
        failures += runTf32(c, tf32Catalog, runs, ranTf32);
        size_t missingTf32 = 0;
        for(const auto& j : tf32Catalog)
        {
            if(ranTf32.count(j) == 0 && ++missingTf32 <= 10)
            {
                std::printf("three-bf16 catalog vector no case admits: %s\n", j.c_str());
            }
        }
        std::printf("three-bf16 catalog coverage: %zu of %zu vectors ran\n",
                    tf32Catalog.size() - missingTf32,
                    tf32Catalog.size());
        failures += missingTf32 != 0 ? 1 : 0;
    }
    // Every catalog vector ran: the block-based buffer (pb) vectors only on the image past 2^31 bytes, so they are
    // excused only when that case was skipped (for memory, or on the emulator).
    size_t missing = 0;
    size_t excused = 0;
    for(const auto& j : catalog)
    {
        if(ran.count(j) != 0 || admittedAny.count(j) != 0)
        {
            continue;
        }
        if(skippedImage && nlohmann::json::parse(j)["pb"].get<int64_t>() == 1)
        {
            ++excused;
            continue;
        }
        if(++missing <= 10)
        {
            std::printf("catalog vector no case admits: %s\n", j.c_str());
        }
    }
    std::printf("catalog coverage: %zu of %zu vectors %s (%zu block-based buffer vectors excused: "
                "%s)\n",
                catalog.size() - missing - excused,
                catalog.size(),
                emu ? "admitted by a case" : "ran",
                excused,
                emu ? "emulator" : "no memory");
    failures += missing != 0 ? 1 : 0;
    for(const auto& [dt, a] : c.reduce)
    {
        jitkcArtifactDestroy(a);
    }
    for(const auto& [dt, a] : c.tile)
    {
        jitkcArtifactDestroy(a);
    }
    for(const auto& [key, a] : c.deep)
    {
        jitkcArtifactDestroy(a);
    }
    for(const auto& m : {c.foldX, c.foldReduce})
    {
        for(const auto& [dt, a] : m)
        {
            jitkcArtifactDestroy(a);
        }
    }
    jitkcArtifactDestroy(c.accurate);
    jitkcArtifactDestroy(c.split);
    jitkcKernelDestroy(frk);
    jitkcKernelDestroy(fxk);
    jitkcKernelDestroy(sk);
    jitkcKernelDestroy(c.tf32);
    jitkcKernelDestroy(ak);
    jitkcKernelDestroy(dk);
    jitkcKernelDestroy(tk);
    jitkcKernelDestroy(rk);
    jitkcKernelDestroy(c.kern);
    jitkcContextDestroy(c.ctx);
    std::printf("%d runs, %s\n", runs, failures != 0 ? "FAILED" : "ALL PASS");
    return failures != 0 ? 1 : 0;
}

} // namespace

int main(int argc, char** argv)
{
    return runTest(argc, argv);
}
