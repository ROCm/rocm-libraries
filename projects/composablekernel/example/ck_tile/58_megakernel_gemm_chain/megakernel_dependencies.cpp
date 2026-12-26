// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Check of the ck_tile::Megakernel stage graph: named stages, a stage with two producers, a stage
// that is turned off (MegakernelNullPhase), dependencies by name and by number, and both signal
// policies. The phases are integer maps with an exact host reference:
//   a  a = f(x)               item = (row, tile)
//   b  b = g(x)               item = (row, tile); later rows cost more, so b finishes after a
//   -  (off)
//   c  c = a + 3 b            item = row: reads tiles of a and b that other workgroups wrote
//   d  d = h(c)               item = (row, tile), after all of c
// Every launch gets new inputs, a / b / c / d are overwritten with a poison pattern before it, and
// the counter buffer is never reset, so an item that ran before its inputs were written, or a
// counter target that is off by a launch, shows up as a wrong word.
//
// Three megakernels run the same graph:
//   by name     c waits for its rows of a and of b (after_rows_of), default policy
//   per item    c waits for its rows of b by name and for all of stage 0 by number; every producer
//               signals per item and the stage-entry instruction prefetch is off
//   control     c waits for a only. It reads b too early and must go wrong in some launch: that
//               the check can tell. Reported, not counted as a failure (it is a race).
// Exit code: 0 pass, 1 wrong result, 2 unsupported arguments, 3 error.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host/arg_parser.hpp"
#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/megakernel/megakernel.hpp"

// The phases live in a named namespace: the megakernel only calls some of a phase's members.
namespace mk_deps {

using index_t      = ck_tile::index_t;
using long_index_t = ck_tile::long_index_t;

constexpr index_t kWarps = 4;
constexpr index_t kLanes = kWarps * 32; // wave32 on the target: words per tile

CK_TILE_HOST_DEVICE uint32_t Mix(uint32_t w, uint32_t mul, uint32_t add, uint32_t rounds)
{
    for(uint32_t i = 0; i < rounds; ++i)
        w = (w ^ (w >> 15)) * mul + add;
    return w;
}

/// out[row, col] = Mix(in[row, col]) with rounds + row * row_rounds rounds. Item = (row, tile of
/// kLanes words), one word per lane; one counter slot per row.
struct MapPhase
{
    static constexpr index_t kBlockSize = kWarps * ck_tile::get_warp_size();
    static constexpr index_t kSlotRows  = 1;
    using barrier_pipeline              = void;
    CK_TILE_DEVICE static auto InitBarriers() {}

    struct Args
    {
        const uint32_t* in;
        uint32_t* out;
        index_t rows;
        index_t cols;
        uint32_t mul;
        uint32_t add;
        uint32_t rounds;
        uint32_t row_rounds;
    };

    CK_TILE_HOST_DEVICE static uint32_t Rounds(const Args& a, index_t row)
    {
        return a.rounds + static_cast<uint32_t>(row) * a.row_rounds;
    }
    CK_TILE_HOST_DEVICE static index_t TilesPerRow(const Args& a)
    {
        return ck_tile::integer_divide_ceil(a.cols, kLanes);
    }
    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a) { return a.rows * TilesPerRow(a); }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args& a) { return a.rows; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args& a, index_t)
    {
        return TilesPerRow(a);
    }
    CK_TILE_DEVICE static index_t SlotOf(const Args& a, index_t work)
    {
        return work / TilesPerRow(a);
    }
    CK_TILE_DEVICE static ck_tile::tuple<index_t, index_t> RowRange(const Args& a, index_t work)
    {
        const index_t r = work / TilesPerRow(a);
        return ck_tile::make_tuple(r, r + 1);
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }
    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        return a.in != nullptr && a.out != nullptr && a.rows > 0 && a.cols > 0;
    }

    template <typename Token>
    CK_TILE_DEVICE static void Run(const Args& a, index_t work, void*, const Token&)
    {
        const index_t tiles   = TilesPerRow(a);
        const index_t row     = work / tiles;
        const index_t c0      = (work % tiles) * kLanes;
        const uint32_t rounds = Rounds(a, row);
        for(index_t lane = ck_tile::get_thread_id(); lane < kLanes; lane += kBlockSize)
        {
            const index_t c = c0 + lane;
            if(c < a.cols)
            {
                const long_index_t i = static_cast<long_index_t>(row) * a.cols + c;
                a.out[i]             = Mix(a.in[i], a.mul, a.add, rounds);
            }
        }
    }
};

/// out[row] = a[row] + 3 * b[row]. Item = a whole row, so its workgroup reads tiles that the
/// workgroups of several producer items wrote.
struct CombinePhase
{
    static constexpr index_t kBlockSize = kWarps * ck_tile::get_warp_size();
    static constexpr index_t kSlotRows  = 1;
    using barrier_pipeline              = void;
    CK_TILE_DEVICE static auto InitBarriers() {}

    struct Args
    {
        const uint32_t* a;
        const uint32_t* b;
        uint32_t* out;
        index_t rows;
        index_t cols;
    };

    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a) { return a.rows; }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args& a) { return a.rows; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args&, index_t) { return 1; }
    CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t work) { return work; }
    CK_TILE_DEVICE static ck_tile::tuple<index_t, index_t> RowRange(const Args&, index_t work)
    {
        return ck_tile::make_tuple(work, work + 1);
    }
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }
    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        return a.a != nullptr && a.b != nullptr && a.out != nullptr && a.rows > 0 && a.cols > 0;
    }

    template <typename Token>
    CK_TILE_DEVICE static void Run(const Args& a, index_t row, void*, const Token&)
    {
        for(index_t c = ck_tile::get_thread_id(); c < a.cols; c += kBlockSize)
        {
            const long_index_t i = static_cast<long_index_t>(row) * a.cols + c;
            a.out[i]             = a.a[i] + 3u * a.b[i];
        }
    }
};

// Stage names.
namespace name {
struct a;
struct b;
struct off;
struct c;
} // namespace name

/// The graph, with the dependencies of c left open. The last stage is unnamed and lists a
/// no_dependency, which the megakernel ignores.
template <typename Policy, typename... CDependencies>
using Graph = ck_tile::MegakernelWithPolicy<
    Policy,
    ck_tile::megakernel_named_stage<name::a, MapPhase>,
    ck_tile::megakernel_named_stage<name::b, MapPhase>,
    ck_tile::megakernel_named_stage<name::off,
                                    ck_tile::MegakernelNullPhase<kWarps>,
                                    ck_tile::after_all_of<name::a>>,
    ck_tile::megakernel_named_stage<name::c, CombinePhase, CDependencies...>,
    ck_tile::megakernel_stage<MapPhase, ck_tile::no_dependency, ck_tile::after_all_of<name::c>>>;

struct PerItemPolicy : ck_tile::megakernel_default_policy
{
    static constexpr bool kDeferSignal               = false;
    static constexpr index_t kStageInstPrefetchPages = 0;
};

using ByName  = Graph<ck_tile::megakernel_default_policy,
                      ck_tile::after_rows_of<name::a>,
                      ck_tile::after_rows_of<name::b>>;
using PerItem = Graph<PerItemPolicy, ck_tile::after_rows_of<name::b>, ck_tile::after_all<0>>;
using Control = Graph<ck_tile::megakernel_default_policy, ck_tile::after_rows_of<name::a>>;

static_assert(ByName::kStageIndex<name::a> == 0 && ByName::kStageIndex<name::b> == 1 &&
                  ByName::kStageIndex<name::off> == 2 && ByName::kStageIndex<name::c> == 3,
              "stage numbers follow the order of the list");

} // namespace mk_deps

namespace {

using namespace mk_deps;

#define HIP_CHECK(expr)                                                                  \
    do                                                                                   \
    {                                                                                    \
        const hipError_t e_ = (expr);                                                    \
        if(e_ != hipSuccess)                                                             \
            throw std::runtime_error(std::string(#expr) + ": " + hipGetErrorString(e_)); \
    } while(0)

constexpr uint32_t kMulA = 0x2C1B3C6Du, kAddA = 0x9E3779B9u;
constexpr uint32_t kMulB = 0x297A2D39u, kAddB = 0x01010101u;
constexpr uint32_t kMulD = 0x85EBCA6Bu, kAddD = 0xC2B2AE35u;

struct Options
{
    index_t rows;
    index_t cols;
    uint32_t slow;
    int launches;
    index_t grid;
};

/// Runs @p MK for o.launches launches; returns how many of them gave a wrong c or d.
template <typename MK>
int run(const char* what, const Options& o, const ck_tile::stream_config& s)
{
    const size_t n     = static_cast<size_t>(o.rows) * o.cols;
    const size_t bytes = n * sizeof(uint32_t);
    ck_tile::DeviceMem x(bytes), a(bytes), b(bytes), c(bytes), d(bytes);

    MapPhase::Args pa{};
    pa.in             = static_cast<const uint32_t*>(x.GetDeviceBuffer());
    pa.out            = static_cast<uint32_t*>(a.GetDeviceBuffer());
    pa.rows           = o.rows;
    pa.cols           = o.cols;
    pa.mul            = kMulA;
    pa.add            = kAddA;
    pa.rounds         = 1;
    pa.row_rounds     = 0;
    MapPhase::Args pb = pa;
    pb.out            = static_cast<uint32_t*>(b.GetDeviceBuffer());
    pb.mul            = kMulB;
    pb.add            = kAddB;
    pb.row_rounds     = o.slow;
    CombinePhase::Args pc{};
    pc.a              = pa.out;
    pc.b              = pb.out;
    pc.out            = static_cast<uint32_t*>(c.GetDeviceBuffer());
    pc.rows           = o.rows;
    pc.cols           = o.cols;
    MapPhase::Args pd = pa;
    pd.in             = pc.out;
    pd.out            = static_cast<uint32_t*>(d.GetDeviceBuffer());
    pd.mul            = kMulD;
    pd.add            = kAddD;

    const typename ck_tile::MegakernelNullPhase<kWarps>::Args off{};
    const typename MK::ArgsTuple args{pa, pb, off, pc, pd};
    ck_tile::DeviceMem counters(static_cast<size_t>(MK::NumCounters(args)) * sizeof(uint32_t));
    counters.SetZero();
    const auto kargs = MK::MakeKargs(args, static_cast<uint32_t*>(counters.GetDeviceBuffer()));
    if(!MK::IsSupportedArgument(kargs))
        throw std::invalid_argument("megakernel arguments not supported");

    const index_t resident = MK::MaxResidentGridSize(s);
    const index_t work     = MapPhase::NumWork(pa);
    const index_t grid     = o.grid > 0 ? std::min(o.grid, resident) : std::min(work, resident);

    std::vector<uint32_t> hx(n), hc(n), hd(n), gc(n), gd(n);
    const std::vector<uint32_t> poison(n, 0xA5A5A5A5u);
    int wrong_launches = 0;
    size_t wrong_words = 0;
    for(int l = 0; l < o.launches; ++l)
    {
        std::mt19937_64 rng(1000u * static_cast<unsigned>(l) + 7u);
        for(auto& v : hx)
            v = static_cast<uint32_t>(rng());
        for(index_t r = 0; r < o.rows; ++r)
        {
            for(index_t col = 0; col < o.cols; ++col)
            {
                const size_t i = static_cast<size_t>(r) * o.cols + col;
                hc[i]          = Mix(hx[i], kMulA, kAddA, MapPhase::Rounds(pa, r)) +
                        3u * Mix(hx[i], kMulB, kAddB, MapPhase::Rounds(pb, r));
                hd[i] = Mix(hc[i], kMulD, kAddD, MapPhase::Rounds(pd, r));
            }
        }
        x.ToDevice(hx.data());
        a.ToDevice(poison.data());
        b.ToDevice(poison.data());
        c.ToDevice(poison.data());
        d.ToDevice(poison.data());
        ck_tile::launch_kernel(s, MK::MakeKernel(grid, kargs));
        HIP_CHECK(hipStreamSynchronize(s.stream_id_));
        c.FromDevice(gc.data());
        d.FromDevice(gd.data());
        size_t bad = 0;
        for(size_t i = 0; i < n; ++i)
            bad += (gc[i] != hc[i]) + (gd[i] != hd[i]);
        wrong_launches += bad != 0;
        wrong_words += bad;
    }
    uint32_t epoch = 0;
    HIP_CHECK(hipMemcpy(&epoch, counters.GetDeviceBuffer(), sizeof(epoch), hipMemcpyDeviceToHost));
    std::printf(
        "  %-9s grid %d (resident %d), %d launches: %d wrong (%zu words), device epoch %u\n",
        what,
        grid,
        resident,
        o.launches,
        wrong_launches,
        wrong_words,
        epoch);
    if(epoch != static_cast<uint32_t>(o.launches))
        throw std::runtime_error("the device epoch does not equal the number of launches");
    return wrong_launches;
}

} // namespace

int main(int argc, char* argv[])
{
    try
    {
        ck_tile::ArgParser arg;
        arg.insert("rows", "64", "rows")
            .insert("cols", "512", "32-bit words per row (128 per tile)")
            .insert("slow", "256", "extra rounds of b per row index: how far b trails a")
            .insert("launches", "8", "launches per megakernel, each with new inputs")
            .insert("grid", "0", "workgroups, 0 = min(items, resident)");
        if(!arg.parse(argc, argv))
            return 2;
        const Options o{arg.get_int("rows"),
                        arg.get_int("cols"),
                        arg.get_uint32("slow"),
                        arg.get_int("launches"),
                        arg.get_int("grid")};
        if(o.rows < 1 || o.cols < 1 || o.launches < 1)
        {
            std::printf("rows, cols and launches must be positive\n");
            return 2;
        }
        const ck_tile::stream_config s{nullptr};
        std::printf("%d rows x %d words, %d + %d + 0 + %d + %d items\n",
                    o.rows,
                    o.cols,
                    o.rows * ck_tile::integer_divide_ceil(o.cols, kLanes),
                    o.rows * ck_tile::integer_divide_ceil(o.cols, kLanes),
                    o.rows,
                    o.rows * ck_tile::integer_divide_ceil(o.cols, kLanes));
        int failures = 0;
        failures += run<ByName>("by name", o, s);
        failures += run<PerItem>("per item", o, s);
        const int control = run<Control>("control", o, s);
        std::printf("  control: c without its dependency on b went wrong in %d of %d launches%s\n",
                    control,
                    o.launches,
                    control == 0 ? " (the check could not tell this time: raise -slow)" : "");
        std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
        return failures == 0 ? 0 : 1;
    }
    catch(const std::invalid_argument& e)
    {
        std::printf("unsupported: %s\n", e.what());
        return 2;
    }
    catch(const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 3;
    }
}
