// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <tuple>
#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/host/stream_utils.hpp"
#include "ck_tile/ops/megakernel/icache.hpp"
#include "ck_tile/ops/megakernel/megakernel_sync.hpp"

namespace ck_tile {

/// @file
/// A megakernel runs several ops ("phases") in one persistent launch. Each workgroup walks the
/// phases in order and, within a phase, takes work items blockIdx.x, blockIdx.x + gridDim.x, ...
/// Phases share one LDS arena sized for the largest. A phase that consumes another phase's output
/// waits on that phase's completion counters instead of a kernel boundary.
///
/// A phase type provides:
/// @code
///   using Args;                                    // trivially copyable device arguments
///   static constexpr index_t kBlockSize;           // waves * get_warp_size() of the compile pass
///   static constexpr index_t kSlotRows;            // output rows covered by one counter slot
///   static constexpr index_t GetSmemSize();
///   CK_TILE_HOST_DEVICE static index_t NumWork(const Args&);
///   CK_TILE_HOST_DEVICE static index_t NumSlots(const Args&);
///   CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args&, index_t slot);
///   CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t work);
///   CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args&, index_t work); // [r0, r1)
///   CK_TILE_HOST static bool IsSupportedArgument(const Args&);
///   using barrier_pipeline;                        // void, or the named barriers it arms
///   CK_TILE_DEVICE static auto InitBarriers();     // collective, once per launch
///   CK_TILE_DEVICE static void Run(const Args&, index_t work, void* smem, Token barriers);
/// @endcode
/// RowRange is read only when a later stage depends on this phase's rows (after_rows).
///
/// Optional launch context, for phases that number their work across launches or ranks (the
/// cross-GPU exchanges): declare Run with a fifth parameter and the megakernel passes it.
/// @code
///   CK_TILE_DEVICE static void Run(const Args&, index_t work, void* smem, Token barriers,
///                                  const megakernel_context&);
/// @endcode
///
/// Optional prefetch hook, for inputs that do not depend on earlier phases (weights):
/// @code
///   static constexpr bool kHasPrefetch = true;
///   CK_TILE_DEVICE static void Prefetch(const Args&, index_t work, void* smem);
/// @endcode
/// If kHasPrefetch is true, every Run(args, work, smem, ...) is immediately preceded by
/// Prefetch(args, work, smem), called before the item waits on its dependency (if any) and after
/// the previous item's LDS reads are ordered. Prefetch may start loads into smem that Run then
/// consumes; between the two, the megakernel itself touches no LDS. Phases without the member are
/// unaffected.
///
/// Optional dry run, for short phases on the critical path whose code and constants would
/// otherwise be fetched only once their input has landed:
/// @code
///   static constexpr bool kHasDryRun = true;
///   CK_TILE_DEVICE static void Run(const Args&, index_t work, void* smem, Token barriers,
///                                  megakernel_dry);
/// @endcode
/// The megakernel then runs every item twice over one copy of the phase's code: a dry pass before
/// the item waits on its dependency, then the real one. In the dry pass the phase runs the same
/// instructions and loads (on whatever its inputs hold at that time) but must write no memory
/// other than its LDS; the megakernel neither waits, counts nor signals for it. The instructions
/// and the weights the item reads are then in the workgroup's caches when the input lands. Not
/// combinable with kHasPrefetch, kHasActiveWork or a launch context. NOT YET RUN ON A GPU.
///
/// Optional runtime work count, for phases whose real work is only known on the device (MoE
/// items of experts nobody routed to):
/// @code
///   static constexpr bool kHasActiveWork = true;
///   CK_TILE_DEVICE static index_t ActiveWork(const Args&); // items [0, ActiveWork) are real
/// @endcode
/// The megakernel reads ActiveWork() once per workgroup and stage, after the first item's
/// dependency wait, so it may read anything that wait makes visible (the stage's inputs and,
/// transitively, everything earlier stages waited for). Items at or past it are neither waited
/// for nor run; if the stage is a producer, their counter slots are credited with one relaxed
/// atomic per run of same-slot items (no fence, no barrier: they wrote nothing), which keeps every
/// slot's per-launch count at ItemsPerSlot(). Consumers need no change. Not combinable with
/// kHasPrefetch (a skipped item's prefetch could land in LDS after the item is dropped).
///
/// Stages and dependencies. A stage is megakernel_stage<Phase, Dependencies...> or, with a name
/// other stages can refer to, megakernel_named_stage<Name, Phase, Dependencies...> (Name: any
/// type, an empty struct will do). A dependency names an earlier stage and how much of it to wait
/// for: after_all<I> / after_rows<I> by stage number, after_all_of<Name> / after_rows_of<Name> by
/// name. A stage may list several; an item runs once all of them hold. List every stage whose
/// output the phase reads. Leaving one out is safe only when a listed producer already waited for
/// the same data before it signalled (release and acquire are transitive); nothing checks that,
/// so prefer the explicit dependency unless the extra poll matters. Checked at compile time: a
/// name resolves to exactly one stage, a producer comes before its consumer, a stage does not
/// name one producer twice, and a stage with work does not wait on a MegakernelNullPhase.
///
/// Workgroup ranges (stages that run side by side). By default the items of a stage are dealt to
/// every workgroup, so two stages that do not depend on each other still run one after the other:
/// a workgroup takes its item of the first before its item of the second. Kargs::wg_first /
/// wg_count (SetWorkgroups) confine a stage to the workgroups [first, first + count): item w then
/// runs on workgroup first + w % count, and the other workgroups walk straight past the stage.
/// Give independent stages disjoint ranges and they overlap; a later stage that needs both lists
/// both as dependencies. A range changes who runs an item, never what it computes.
///
/// Deadlock: a workgroup waits only on items of earlier phases, so the launch makes progress only
/// if every workgroup is resident at once. Launch at most MaxResidentGridSize() workgroups.
///
/// Launch: Megakernel::Launch(stream, grid, kargs), or launch_kernel(s, MakeKernel(grid, kargs)).
/// Both go through megakernel_entry, the one kernel emitted per megakernel: it tells the device
/// where the code ends, which the stage-entry instruction prefetch needs, and it is the kernel
/// MaxResidentGridSize() asks the runtime about. Launching operator() through another entry point
/// (make_kernel) still works, without that prefetch.
///
/// Tuning: MegakernelWithPolicy<Policy, Stages...> takes a policy (megakernel_default_policy, or
/// a type derived from it that overrides a member); Megakernel<Stages...> uses the default.
///
/// Counters: one zeroed buffer of NumCounters() words, kept across launches. Its first two words
/// track the launch epoch on the device, so a launch needs no reset and can be replayed by a graph.
/// Split-K phases that accumulate with atomics still need their output zeroed by the caller.
///
/// Stage trace (profiling, off unless Kargs::trace is set): workgroup b writes TraceWords() 64-bit
/// words at trace + b * TraceWords(): [0] the steady clock at entry, then per stage s
/// [1 + 3 s] the clock when it left stage s, [2 + 3 s] clock ticks spent waiting on dependencies
/// in stage s, [3 + 3 s] items it ran in stage s. The clock is __builtin_readsteadycounter()
/// (hipDeviceAttributeWallClockRate kHz).
/// With Policy::kTraceItems (profiling builds) three more words per stage follow that block, at
/// [1 + 3 S + 3 s + {0, 1, 2}] for S stages: the clock when the workgroup's first item of stage s
/// left its dependency wait, when that item's Run returned, and when its last item's Run returned
/// (all 0 when it ran no item). The stage's end minus the last mark is the cost of signalling.

/// Name of a stage that was given none (megakernel_stage).
struct megakernel_unnamed
{
};

/// Stage dependency: none. Accepted in a dependency list and ignored.
struct no_dependency
{
    static constexpr bool kByName      = false;
    static constexpr index_t kProducer = -1;
    static constexpr bool kRows        = false;
};

/// Stage dependency: wait until every item of stage number @p Producer is done.
template <index_t Producer>
struct after_all
{
    static constexpr bool kByName      = false;
    static constexpr index_t kProducer = Producer;
    static constexpr bool kRows        = false;
};

/// Stage dependency: wait until stage number @p Producer has finished the output rows this item
/// reads, i.e. this phase's RowRange() of the item, in units of the producer's kSlotRows.
template <index_t Producer>
struct after_rows
{
    static constexpr bool kByName      = false;
    static constexpr index_t kProducer = Producer;
    static constexpr bool kRows        = true;
};

/// after_all, with the producer given by the name of its megakernel_named_stage.
template <typename Name_>
struct after_all_of
{
    using Name                    = Name_;
    static constexpr bool kByName = true;
    static constexpr bool kRows   = false;
};

/// after_rows, with the producer given by the name of its megakernel_named_stage.
template <typename Name_>
struct after_rows_of
{
    using Name                    = Name_;
    static constexpr bool kByName = true;
    static constexpr bool kRows   = true;
};

/// True when phase @p T declares kHasPrefetch = true (see the file comment).
template <typename T, typename = void>
struct megakernel_phase_has_prefetch : std::false_type
{
};
template <typename T>
struct megakernel_phase_has_prefetch<T, std::void_t<decltype(T::kHasPrefetch)>>
    : std::bool_constant<T::kHasPrefetch>
{
};

/// True when phase @p T declares kHasActiveWork = true (see the file comment).
template <typename T, typename = void>
struct megakernel_phase_has_active_work : std::false_type
{
};
template <typename T>
struct megakernel_phase_has_active_work<T, std::void_t<decltype(T::kHasActiveWork)>>
    : std::bool_constant<T::kHasActiveWork>
{
};

/// True when phase @p T declares kIsNull = true: it never has work (MegakernelNullPhase).
template <typename T, typename = void>
struct megakernel_phase_is_null : std::false_type
{
};
template <typename T>
struct megakernel_phase_is_null<T, std::void_t<decltype(T::kIsNull)>>
    : std::bool_constant<T::kIsNull>
{
};

/// True when phase @p T declares kHasDryRun = true (see the file comment).
template <typename T, typename = void>
struct megakernel_phase_has_dry_run : std::false_type
{
};
template <typename T>
struct megakernel_phase_has_dry_run<T, std::void_t<decltype(T::kHasDryRun)>>
    : std::bool_constant<T::kHasDryRun>
{
};

/// True when phase @p T declares Run with the launch context as fifth parameter.
template <typename T, typename Token, typename = void>
struct megakernel_phase_takes_context : std::false_type
{
};
template <typename T, typename Token>
struct megakernel_phase_takes_context<
    T,
    Token,
    std::void_t<decltype(T::Run(std::declval<const typename T::Args&>(),
                                index_t{},
                                std::declval<void*>(),
                                std::declval<const Token&>(),
                                std::declval<const megakernel_context&>()))>> : std::true_type
{
};

/// One phase of a megakernel and what it waits for (any number of dependencies, see the file
/// comment).
template <typename Phase_, typename... Dependencies_>
struct megakernel_stage
{
    using Phase        = remove_cvref_t<Phase_>;
    using Name         = megakernel_unnamed;
    using Dependencies = std::tuple<Dependencies_...>; // a type list, never instantiated
};

/// megakernel_stage with a name: later stages may wait on it with after_all_of<Name_> /
/// after_rows_of<Name_>, and the host finds its number as Megakernel::kStageIndex<Name_>.
template <typename Name_, typename Phase_, typename... Dependencies_>
struct megakernel_named_stage
{
    using Phase        = remove_cvref_t<Phase_>;
    using Name         = Name_;
    using Dependencies = std::tuple<Dependencies_...>;
};

/// A stage with no work: stands in for a stage that a configuration turns off, so the stage list
/// (its numbers, arguments and trace) keeps one shape. It never signals, so a stage with work must
/// not wait on it: that is a compile error.
template <index_t kNumWarps>
struct MegakernelNullPhase
{
    struct Args
    {
    };
    static constexpr bool kIsNull       = true;
    static constexpr index_t kBlockSize = kNumWarps * get_warp_size();
    static constexpr index_t kSlotRows  = 1;
    using barrier_pipeline              = void;
    CK_TILE_DEVICE static auto InitBarriers() {}
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }
    CK_TILE_HOST_DEVICE static index_t NumWork(const Args&) { return 0; }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args&) { return 0; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args&, index_t) { return 1; }
    CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t) { return 0; }
    CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args&, index_t)
    {
        return make_tuple(index_t{0}, index_t{0});
    }
    CK_TILE_HOST static bool IsSupportedArgument(const Args&) { return true; }
    template <typename Token>
    CK_TILE_DEVICE static void Run(const Args&, index_t, void*, const Token&)
    {
    }
};

/// Compile-time tuning of a megakernel. To change a setting, derive from this and redeclare the
/// member, then use MegakernelWithPolicy<YourPolicy, Stages...>.
struct megakernel_default_policy
{
    /// A producer whose consumers all wait after_all gains nothing from an early per-item signal
    /// (only the stage's last item unblocks them), so each workgroup publishes its items once, at
    /// the end of the stage: one release and one barrier per workgroup and stage instead of one
    /// per item. false: every item signals.
    static constexpr bool kDeferSignal = true;

    /// Code of a stage deep in a large megakernel is cold in the instruction cache when the stage
    /// starts (the launch only prefetches the first 32 KB), and a straight-line phase (one
    /// unrolled item per workgroup) then waits on every 128 B line. A workgroup with work in a
    /// stage prefetches this many 4 KB pages of code (the dependency wait and the phase body that
    /// follow) into its WGP's instruction cache before it waits. 0: off. Needs megakernel_entry.
    static constexpr index_t kStageInstPrefetchPages = 16;

    /// Item marks in the stage trace (see the file comment): where a stage's time goes between
    /// the wait, the first item and the rest. One more clock read per item while a trace is
    /// taken, so for profiling builds only. false: the trace has no marks and costs nothing more.
    static constexpr bool kTraceItems = false;
};

// Every megakernel entry point of a code object goes into one section, so the device knows where
// that code ends: the stage-entry instruction prefetch must stop there (s_prefetch_inst faults on
// an unmapped page). Code of another megakernel in the same section is mapped, so reaching into
// it is harmless.
CK_TILE_ICACHE_DECLARE_SECTION(ck_tile_megakernel);

/// The kernel of megakernel @p MK: launch this one (Megakernel::Launch / MakeKernel do).
template <typename MK>
__global__ __launch_bounds__(MK::kBlockSize)
    CK_TILE_ICACHE_SECTION(ck_tile_megakernel) void megakernel_entry(typename MK::Kargs kargs)
{
#if defined(__HIP_DEVICE_COMPILE__)
    kargs.code_end = reinterpret_cast<uint64_t>(__stop_ck_tile_megakernel);
    MK{}(kargs);
#else
    ignore = kargs;
#endif
}

template <typename Policy, typename... Stages>
struct MegakernelWithPolicy
{
    static constexpr index_t kNumStages = sizeof...(Stages);
    static_assert(kNumStages > 0, "a megakernel needs at least one stage");

    template <index_t I>
    using stage_t = std::tuple_element_t<I, std::tuple<Stages...>>;
    template <index_t I>
    using phase_t = typename stage_t<I>::Phase;

    using ArgsTuple = tuple<typename Stages::Phase::Args...>;

    static constexpr index_t kBlockSize = phase_t<0>::kBlockSize;
    static_assert(((Stages::Phase::kBlockSize == kBlockSize) && ...),
                  "every phase must be built for the same workgroup size");

    // kBlockSize follows the compile pass: the host pass sees 64-lane waves, gfx1250 runs 32, so
    // the launch size comes from the wave count, which both passes agree on.
    static constexpr index_t kNumWaves = kBlockSize / get_warp_size();

    // At least one byte: a zero-size __shared__ array does not compile.
    static constexpr index_t kSmemSize = max(index_t{1}, Stages::Phase::GetSmemSize()...);

    /// Words at the start of the counter buffer: [0] last finished epoch, [1] workgroups exited.
    static constexpr index_t kStateWords = 2;

    struct Kargs
    {
        ArgsTuple args;
        uint32_t* counters;
        index_t slot_offset[kNumStages];
        uint64_t* trace = nullptr; // optional stage trace, see the file comment
        /// End of the code a stage-entry instruction prefetch may touch
        /// (Policy::kStageInstPrefetchPages); 0 turns it off. s_prefetch_inst faults on an unmapped
        /// page, so megakernel_entry sets it to the end of its code section on the device. The
        /// host leaves it 0.
        uint64_t code_end = 0;
        /// Workgroup range of each stage (see the file comment): the stage's items run on
        /// workgroups [wg_first, wg_first + wg_count). wg_count 0 (the default): the whole grid.
        index_t wg_first[kNumStages] = {};
        index_t wg_count[kNumStages] = {};
    };

    /// 64-bit words of the stage trace per workgroup.
    CK_TILE_HOST_DEVICE static constexpr index_t TraceWords()
    {
        return 1 + (Policy::kTraceItems ? 6 : 3) * kNumStages;
    }

    private:
    template <index_t I>
    using deps_t = typename stage_t<I>::Dependencies;
    template <index_t I>
    static constexpr index_t kNumDeps = static_cast<index_t>(std::tuple_size_v<deps_t<I>>);
    template <index_t I, index_t D>
    using dep_t = std::tuple_element_t<D, deps_t<I>>;

    template <typename Name>
    static constexpr index_t StageIndex()
    {
        static_assert(!std::is_same_v<Name, megakernel_unnamed>,
                      "megakernel: megakernel_unnamed is not a stage name");
        constexpr index_t kMatches =
            (index_t{0} + ... + (std::is_same_v<typename Stages::Name, Name> ? 1 : 0));
        static_assert(kMatches != 0, "megakernel: no stage has this name");
        static_assert(kMatches <= 1, "megakernel: two stages share this name");
        index_t r = -1;
        index_t i = 0;
        ((r = std::is_same_v<typename Stages::Name, Name> ? i : r, ++i), ...);
        return r;
    }

    /// Stage number of the producer a dependency names, or -1 for no_dependency.
    template <typename Dep>
    static constexpr index_t ProducerOf()
    {
        if constexpr(Dep::kByName)
            return StageIndex<typename Dep::Name>();
        else
            return Dep::kProducer;
    }

    /// Producer of dependency D of stage I.
    template <index_t I, index_t D>
    static constexpr index_t kProducer = ProducerOf<dep_t<I, D>>();

    template <index_t I>
    static constexpr bool kHasDependency = []() {
        bool r = false;
        static_for<0, kNumDeps<I>, 1>{}([&](auto d) { r = r || (kProducer<I, d.value>) >= 0; });
        return r;
    }();

    // Stage I signals its counters only if a later stage waits on it.
    template <index_t I>
    static constexpr bool kIsProducer = []() {
        bool r = false;
        static_for<I + 1, kNumStages, 1>{}([&](auto j) {
            constexpr index_t J = j.value;
            static_for<0, kNumDeps<J>, 1>{}([&](auto d) { r = r || (kProducer<J, d.value>) == I; });
        });
        return r;
    }();

    // Stage I has a consumer that waits for some of its rows (after_rows).
    template <index_t I>
    static constexpr bool kHasRowConsumer = []() {
        bool r = false;
        static_for<I + 1, kNumStages, 1>{}([&](auto j) {
            constexpr index_t J = j.value;
            static_for<0, kNumDeps<J>, 1>{}([&](auto d) {
                r = r || ((kProducer<J, d.value>) == I && dep_t<J, d.value>::kRows);
            });
        });
        return r;
    }();

    // See megakernel_default_policy::kDeferSignal.
    template <index_t I>
    static constexpr bool kDeferSignal =
        Policy::kDeferSignal && kIsProducer<I> && !kHasRowConsumer<I>;

    /// The compile-time checks of stage I's dependencies (see the file comment).
    template <index_t I>
    static constexpr void check_stage()
    {
        static_for<0, kNumDeps<I>, 1>{}([](auto d) {
            constexpr index_t P = kProducer<I, d.value>;
            static_assert(P < I, "megakernel: a stage may only wait on an earlier stage");
            if constexpr(P >= 0)
            {
                static_assert(megakernel_phase_is_null<phase_t<I>>::value ||
                                  !megakernel_phase_is_null<phase_t<P>>::value,
                              "megakernel: a stage with work waits on a null stage, which orders "
                              "nothing");
                static_for<0, d.value, 1>{}([](auto e) {
                    static_assert((kProducer<I, e.value>) != P,
                                  "megakernel: a stage names the same producer twice");
                });
            }
        });
    }

    static constexpr void check_stages()
    {
        static_for<0, kNumStages, 1>{}([](auto i) { check_stage<i.value>(); });
    }

    // A kernel arms at most one named barrier pipeline, so every phase that uses one must agree.
    template <typename T>
    static constexpr bool has_barriers = !std::is_void_v<typename T::barrier_pipeline>;

    static constexpr index_t kFirstBarrierStage = []() {
        index_t r = -1;
        static_for<0, kNumStages, 1>{}([&](auto i) {
            if(r < 0 && has_barriers<phase_t<i.value>>)
                r = i.value;
        });
        return r;
    }();

    struct no_barriers
    {
    };

    CK_TILE_DEVICE static auto InitBarriers()
    {
        if constexpr(kFirstBarrierStage < 0)
            return no_barriers{};
        else
            return phase_t<kFirstBarrierStage>::InitBarriers();
    }

    /// Slots of the producer a workgroup has already seen complete in the current stage. Counters
    /// only grow within a launch, so a slot seen complete stays complete: an after_all stage waits
    /// once, an after_rows stage only for slots outside the range it has already waited for.
    struct dep_cache
    {
        index_t s0 = 0;
        index_t s1 = 0;
    };

    /// Waits (in the poll wave) until dependency D of stage I holds for item @p work. Returns
    /// whether it had to look: the workgroup must then acquire() before it reads the producer's
    /// output (megakernel_counter::acquire, once for all the dependencies of the item). The
    /// result is the same in every wave of the workgroup.
    template <index_t I, index_t D>
    CK_TILE_DEVICE static bool
    PollDependency(const Kargs& kargs, index_t work, uint32_t epoch, dep_cache& seen)
    {
        using Dep            = dep_t<I, D>;
        constexpr index_t P  = kProducer<I, D>;
        using Producer       = phase_t<P>;
        const auto& p_args   = kargs.args.at(number<P>{});
        const uint32_t* base = kargs.counters + kargs.slot_offset[P];

        index_t s0 = 0;
        index_t s1 = amd_wave_read_first_lane(Producer::NumSlots(p_args));
        if constexpr(Dep::kRows)
        {
            const auto [r0, r1] = phase_t<I>::RowRange(kargs.args.at(number<I>{}), work);
            s0 = amd_wave_read_first_lane(static_cast<index_t>(r0) / Producer::kSlotRows);
            s1 = amd_wave_read_first_lane(
                min(s1, integer_divide_ceil(static_cast<index_t>(r1), Producer::kSlotRows)));
        }
        if(s0 >= seen.s0 && s1 <= seen.s1)
            return false; // already waited for (uniform: every operand is wave-uniform)
        // Poll only the part outside the known range when they overlap or touch.
        index_t p0 = s0, p1 = s1;
        if(s0 <= seen.s1 && s1 >= seen.s0 && seen.s1 > seen.s0)
        {
            if(s0 >= seen.s0)
                p0 = seen.s1;
            else if(s1 <= seen.s1)
                p1 = seen.s0;
        }
        if(megakernel_counter::is_poll_wave())
        {
            // One slot per lane: the slot loads of a wave are in flight together.
            const index_t lane = static_cast<index_t>(threadIdx.x);
            for(index_t s = p0 + lane; s < p1; s += get_warp_size())
            {
                const uint32_t items = static_cast<uint32_t>(Producer::ItemsPerSlot(p_args, s));
                megakernel_counter::poll_lane(base + s, epoch * items);
            }
        }
        if(s0 <= seen.s1 && s1 >= seen.s0 && seen.s1 > seen.s0)
        {
            seen.s0 = min(seen.s0, s0);
            seen.s1 = max(seen.s1, s1);
        }
        else
        {
            seen.s0 = s0;
            seen.s1 = s1;
        }
        return true;
    }

    CK_TILE_DEVICE static uint64_t TraceClock() { return __builtin_readsteadycounter(); }

    template <index_t I, typename Token>
    CK_TILE_DEVICE static void
    RunStage(const Kargs& kargs, void* smem, uint32_t epoch, const Token& barriers)
    {
        using Phase        = phase_t<I>;
        const auto& args   = kargs.args.at(number<I>{});
        const index_t num  = amd_wave_read_first_lane(Phase::NumWork(args));
        const index_t grid = amd_wave_read_first_lane(static_cast<index_t>(gridDim.x));
        // The stage's workgroup range: this workgroup is number `wg` of the `stride` that share
        // the stage's items (item w runs on number w % stride), or takes none.
        const index_t wg_cnt = amd_wave_read_first_lane(kargs.wg_count[I]);
        const index_t stride = wg_cnt > 0 ? wg_cnt : grid;
        const index_t wg     = amd_wave_read_first_lane(static_cast<index_t>(blockIdx.x)) -
                           amd_wave_read_first_lane(kargs.wg_first[I]);
        const bool in_range = wg >= 0 && wg < stride;
        // First item of this workgroup; `num` when it has none.
        const index_t first_w = in_range ? wg : num;
        const bool trace      = kargs.trace != nullptr;
        uint64_t waited       = 0;
        uint32_t items        = 0;
        // Policy::kTraceItems: the first item's start and end, the last item's end.
        uint64_t mark_start = 0, mark_first = 0, mark_last = 0;
        constexpr index_t kDeps = kNumDeps<I>;
        dep_cache seen[kDeps > 0 ? kDeps : 1]; // one per dependency
        const megakernel_context ctx{epoch, stride};

        check_stage<I>();

        // See megakernel_default_policy::kStageInstPrefetchPages.
        if constexpr(Policy::kStageInstPrefetchPages > 0)
        {
            if(kargs.code_end != 0 && first_w < num && megakernel_counter::is_poll_wave())
            {
                constexpr uint64_t kChunk =
                    uint64_t(icache::kMaxPrefetchLines) * icache::kLineBytes;
                uint64_t a = __builtin_amdgcn_s_getpc() & ~uint64_t(icache::kLineBytes - 1);
                const uint64_t end =
                    min(a + uint64_t(Policy::kStageInstPrefetchPages) * 4096, kargs.code_end);
                for(; a + kChunk <= end; a += kChunk)
                    icache::prefetch_inst<icache::kMaxPrefetchLines>(a);
                // Up to the end of the code one line at a time: a whole chunk would reach past it.
                for(; a < end; a += icache::kLineBytes)
                    icache::prefetch_inst<1>(a);
            }
        }

        constexpr bool kActive = megakernel_phase_has_active_work<Phase>::value;
        static_assert(!(kActive && megakernel_phase_has_prefetch<Phase>::value),
                      "kHasActiveWork and kHasPrefetch do not combine");
        index_t active   = num; // real items; known after the first wait when kActive
        bool have_active = !kActive;
        // Credits of skipped items not yet added: count for slot credit_slot.
        index_t credit_slot     = -1;
        uint32_t credit         = 0;
        const auto flush_credit = [&]() {
            if(credit > 0 && threadIdx.x == 0)
                __scoped_atomic_fetch_add(kargs.counters + kargs.slot_offset[I] + credit_slot,
                                          credit,
                                          __ATOMIC_RELAXED,
                                          __MEMORY_SCOPE_DEVICE);
            credit = 0;
        };
        const auto skip = [&](index_t w) {
            if constexpr(kIsProducer<I>)
            {
                const index_t slot = amd_wave_read_first_lane(Phase::SlotOf(args, w));
                if(slot != credit_slot)
                {
                    flush_credit();
                    credit_slot = slot;
                }
                ++credit;
            }
            else
            {
                ignore = w;
            }
        };

        for(index_t w = first_w; w < num; w += stride)
        {
            if constexpr(kActive)
            {
                if(have_active && w >= active)
                {
                    skip(w);
                    continue;
                }
            }
            if constexpr(megakernel_phase_has_dry_run<Phase>::value)
            {
                static_assert(!kActive && !megakernel_phase_has_prefetch<Phase>::value,
                              "kHasDryRun does not combine with kHasActiveWork or kHasPrefetch");
                // One copy of Phase::Run, run twice: dry before the wait, then for real. `pass`
                // is 0 at run time, which the compiler cannot know, and the loop must not be
                // unrolled: with a copy of the code per pass the dry one would warm nothing.
                index_t pass = static_cast<index_t>(gridDim.x == 0);
#pragma clang loop unroll(disable)
                for(;;)
                {
                    const megakernel_dry dry{pass == 0};
                    // Orders the earlier LDS reads (the previous item's, the dry pass's) before
                    // this pass's writes.
                    s_waitcnt_barrier();
                    if(!dry.dry)
                    {
                        if constexpr(kHasDependency<I>)
                        {
                            const uint64_t t0 = trace ? TraceClock() : 0;
                            bool looked       = false;
                            static_for<0, kDeps, 1>{}([&](auto d) {
                                if constexpr((kProducer<I, d.value>) >= 0)
                                    looked = PollDependency<I, d.value>(
                                                 kargs, w, epoch, seen[d.value]) ||
                                             looked;
                            });
                            if(looked)
                                megakernel_counter::acquire();
                            if(trace)
                                waited += TraceClock() - t0;
                        }
                        if constexpr(Policy::kTraceItems)
                        {
                            if(trace && items == 0)
                                mark_start = TraceClock();
                        }
                        ++items;
                    }
                    if constexpr(has_barriers<Phase>)
                        Phase::Run(args, w, smem, barriers, dry);
                    else
                        Phase::Run(args, w, smem, no_barriers{}, dry);
                    if(!dry.dry)
                        break;
                    ++pass;
                }
            }
            else
            {
                // Orders the previous item's (or phase's) LDS reads before this item's writes.
                s_waitcnt_barrier();
                // Loads that need nothing from earlier phases start before the wait.
                if constexpr(megakernel_phase_has_prefetch<Phase>::value)
                {
                    Phase::Prefetch(args, w, smem);
                }
                if constexpr(kHasDependency<I>)
                {
                    const uint64_t t0 = trace ? TraceClock() : 0;
                    // Poll every dependency, then join and acquire once for all of them.
                    bool looked = false;
                    static_for<0, kDeps, 1>{}([&](auto d) {
                        if constexpr((kProducer<I, d.value>) >= 0)
                            looked = PollDependency<I, d.value>(kargs, w, epoch, seen[d.value]) ||
                                     looked;
                    });
                    if(looked)
                        megakernel_counter::acquire();
                    if(trace)
                        waited += TraceClock() - t0;
                }
                if constexpr(kActive)
                {
                    if(!have_active)
                    {
                        active      = amd_wave_read_first_lane(min(num, Phase::ActiveWork(args)));
                        have_active = true;
                        if(w >= active)
                        {
                            skip(w);
                            continue;
                        }
                    }
                }
                if constexpr(Policy::kTraceItems)
                {
                    if(trace && items == 0)
                        mark_start = TraceClock();
                }
                ++items;

                const auto run_item = [&](const auto& token) {
                    if constexpr(megakernel_phase_takes_context<
                                     Phase,
                                     remove_cvref_t<decltype(token)>>::value)
                        Phase::Run(args, w, smem, token, ctx);
                    else
                        Phase::Run(args, w, smem, token);
                };
                if constexpr(has_barriers<Phase>)
                {
                    static_assert(std::is_same_v<Token, decltype(Phase::InitBarriers())>,
                                  "phases arm different named barrier pipelines");
                    run_item(barriers);
                }
                else
                {
                    run_item(no_barriers{});
                }
            } // not a dry-run phase
            if constexpr(Policy::kTraceItems)
            {
                if(trace)
                {
                    mark_last = TraceClock();
                    if(items == 1)
                        mark_first = mark_last;
                }
            }

            if constexpr(kIsProducer<I> && !kDeferSignal<I>)
            {
                megakernel_counter::signal(kargs.counters + kargs.slot_offset[I] +
                                           Phase::SlotOf(args, w));
            }
        }
        if constexpr(kDeferSignal<I>)
        {
            if(items > 0)
            {
                // The items this workgroup ran: w = first_w + k * stride below `limit`.
                const index_t limit = amd_wave_read_first_lane(kActive ? min(num, active) : num);
                s_wait_tensorcnt<0>();
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
                __syncthreads();
                if(megakernel_counter::is_poll_wave())
                {
                    // One agent-scope release for the whole workgroup (cumulative through the
                    // barrier), then one relaxed add per item, spread over the wave's lanes.
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                    for(index_t w = first_w + static_cast<index_t>(threadIdx.x) * stride; w < limit;
                        w += get_warp_size() * stride)
                    {
                        __scoped_atomic_fetch_add(kargs.counters + kargs.slot_offset[I] +
                                                      Phase::SlotOf(args, w),
                                                  1u,
                                                  __ATOMIC_RELAXED,
                                                  __MEMORY_SCOPE_DEVICE);
                    }
                }
            }
        }
        if constexpr(kActive && kIsProducer<I>)
        {
            flush_credit();
        }
        if(trace && threadIdx.x == 0)
        {
            uint64_t* t  = kargs.trace + static_cast<long_index_t>(blockIdx.x) * TraceWords();
            t[1 + 3 * I] = TraceClock();
            t[2 + 3 * I] = waited;
            t[3 + 3 * I] = items;
            if constexpr(Policy::kTraceItems)
            {
                uint64_t* m = t + 1 + 3 * kNumStages + 3 * I;
                m[0]        = mark_start;
                m[1]        = mark_first;
                m[2]        = mark_last;
            }
        }
    }

    public:
    /// Number of the stage named @p Name (megakernel_named_stage), for kargs.args.at(), the
    /// stage trace and phase_t<>. A compile error unless exactly one stage has that name.
    template <typename Name>
    static constexpr index_t kStageIndex = StageIndex<Name>();

    /// Confines stage @p stage to the workgroups [first, first + count) of the launch (see the
    /// file comment); count 0 gives it the whole grid again. Call after MakeKargs.
    CK_TILE_HOST static void
    SetWorkgroups(Kargs& kargs, index_t stage, index_t first, index_t count)
    {
        kargs.wg_first[stage] = first;
        kargs.wg_count[stage] = count;
    }

    /// Threads per workgroup on the device we launch on (wave32 on gfx1250).
    CK_TILE_HOST static dim3 BlockSize() { return dim3(kNumWaves * (is_wave32() ? 32 : 64)); }

    CK_TILE_HOST static index_t NumCounters(const ArgsTuple& args)
    {
        index_t n = kStateWords;
        static_for<0, kNumStages, 1>{}(
            [&](auto i) { n += phase_t<i.value>::NumSlots(args.at(number<i.value>{})); });
        return n;
    }

    /// @param counters NumCounters(args) words, zeroed once and reused by every launch.
    CK_TILE_HOST static Kargs MakeKargs(const ArgsTuple& args, uint32_t* counters)
    {
        check_stages();
        Kargs k{args, counters, {}};
        index_t off = kStateWords;
        static_for<0, kNumStages, 1>{}([&](auto i) {
            k.slot_offset[i.value] = off;
            off += phase_t<i.value>::NumSlots(args.at(number<i.value>{}));
        });
        return k;
    }

    CK_TILE_HOST static bool IsSupportedArgument(const Kargs& kargs)
    {
        bool ok = kargs.counters != nullptr;
        static_for<0, kNumStages, 1>{}([&](auto i) {
            ok = ok && phase_t<i.value>::IsSupportedArgument(kargs.args.at(number<i.value>{}));
        });
        return ok;
    }

    /// The largest grid whose workgroups are all resident at once; launch at most this many.
    CK_TILE_HOST static index_t MaxResidentGridSize(const stream_config& s)
    {
        const auto kernel = megakernel_entry<MegakernelWithPolicy>;
        int occupancy     = 0;
        hip_check_error(
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, BlockSize().x, 0));
        return get_available_compute_units(s) * occupancy;
    }

    /// Launches the megakernel on @p grid workgroups of @p stream (at most MaxResidentGridSize()).
    CK_TILE_HOST static void Launch(hipStream_t stream, index_t grid, const Kargs& kargs)
    {
        const auto kernel = megakernel_entry<MegakernelWithPolicy>;
        kernel<<<dim3(grid), BlockSize(), 0, stream>>>(kargs);
    }

    /// The same launch as a callable for launch_kernel().
    CK_TILE_HOST static auto MakeKernel(index_t grid, const Kargs& kargs)
    {
        return [=](const stream_config& s) { Launch(s.stream_id_, grid, kargs); };
    }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
        // 16-byte aligned: phases use 64-bit LDS atomics and vector LDS accesses on the arena.
        __shared__ alignas(16) char smem[kSmemSize];

        // The previous launch on this stream has finished, so its epoch store is visible.
        uint32_t* state      = kargs.counters;
        const uint32_t epoch = megakernel_counter::load(state) + 1;
        if constexpr(Policy::kStageInstPrefetchPages > 0)
            enable_scalar_prefetch(); // s_prefetch_inst is a no-op without MODE.SCALAR_PREFETCH_EN

        if(kargs.trace != nullptr && threadIdx.x == 0)
            kargs.trace[static_cast<long_index_t>(blockIdx.x) * TraceWords()] = TraceClock();

        const auto barriers = InitBarriers();
        static_for<0, kNumStages, 1>{}(
            [&](auto i) { RunStage<i.value>(kargs, smem, epoch, barriers); });

        // The last workgroup out publishes the epoch for the next launch.
        __syncthreads();
        if(threadIdx.x == 0)
        {
            const uint32_t grid = gridDim.x * gridDim.y * gridDim.z;
            const uint32_t prev =
                __scoped_atomic_fetch_add(state + 1, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if(prev == grid - 1)
            {
                __scoped_atomic_store_n(state + 1, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(state, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
};

/// A megakernel with the default policy.
template <typename... Stages>
using Megakernel = MegakernelWithPolicy<megakernel_default_policy, Stages...>;

} // namespace ck_tile
