// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Debug.hpp>
#include <Tensile/DefaultPersistentLaunch.hpp>
#include <Tensile/Utils.hpp>
#include <Tensile/hip/HipHardware.hpp>

#include <origami/hardware.hpp>
#include <rocisa/include/enum.hpp>
#include <tilewright/model.hpp>
#include <tilewright/types.hpp>

namespace TensileLite
{
    inline tilewright::DataType datatypeToTilewrightDatatype(rocisa::DataType type)
    {
        switch(type)
        {
        case rocisa::DataType::Float:
            return tilewright::DataType::Float;
        case rocisa::DataType::Double:
            return tilewright::DataType::Double;
        case rocisa::DataType::ComplexFloat:
            return tilewright::DataType::ComplexFloat;
        case rocisa::DataType::ComplexDouble:
            return tilewright::DataType::ComplexDouble;
        case rocisa::DataType::Half:
            return tilewright::DataType::Half;
        case rocisa::DataType::Int8x4:
            return tilewright::DataType::Int8x4;
        case rocisa::DataType::Int32:
            return tilewright::DataType::Int32;
        case rocisa::DataType::BFloat16:
            return tilewright::DataType::BFloat16;
        case rocisa::DataType::Int8:
            return tilewright::DataType::Int8;
        case rocisa::DataType::Int64:
            return tilewright::DataType::Int64;
        case rocisa::DataType::XFloat32:
            return tilewright::DataType::XFloat32;
        case rocisa::DataType::Float8_fnuz:
            return tilewright::DataType::Float8_fnuz;
        case rocisa::DataType::BFloat8_fnuz:
            return tilewright::DataType::BFloat8_fnuz;
        case rocisa::DataType::Float8BFloat8_fnuz:
            return tilewright::DataType::Float8BFloat8_fnuz;
        case rocisa::DataType::BFloat8Float8_fnuz:
            return tilewright::DataType::BFloat8Float8_fnuz;
        case rocisa::DataType::Float8:
            return tilewright::DataType::Float8;
        case rocisa::DataType::BFloat8:
            return tilewright::DataType::BFloat8;
        case rocisa::DataType::Float8BFloat8:
            return tilewright::DataType::Float8BFloat8;
        case rocisa::DataType::BFloat8Float8:
            return tilewright::DataType::BFloat8Float8;
        case rocisa::DataType::Float6:
            return tilewright::DataType::Float6;
        case rocisa::DataType::BFloat6:
            return tilewright::DataType::BFloat6;
        case rocisa::DataType::Float4:
            return tilewright::DataType::Float4;
        default:
            return tilewright::DataType::None;
        }
    }

    inline rocisa::DataType tilewrightToRocisaDatatype(tilewright::DataType type)
    {
        switch(type)
        {
        case tilewright::DataType::Float:
            return rocisa::DataType::Float;
        case tilewright::DataType::Double:
            return rocisa::DataType::Double;
        case tilewright::DataType::ComplexFloat:
            return rocisa::DataType::ComplexFloat;
        case tilewright::DataType::ComplexDouble:
            return rocisa::DataType::ComplexDouble;
        case tilewright::DataType::Half:
            return rocisa::DataType::Half;
        case tilewright::DataType::Int8x4:
            return rocisa::DataType::Int8x4;
        case tilewright::DataType::Int32:
            return rocisa::DataType::Int32;
        case tilewright::DataType::BFloat16:
            return rocisa::DataType::BFloat16;
        case tilewright::DataType::Int8:
            return rocisa::DataType::Int8;
        case tilewright::DataType::Int64:
            return rocisa::DataType::Int64;
        case tilewright::DataType::XFloat32:
            return rocisa::DataType::XFloat32;
        case tilewright::DataType::Float8_fnuz:
            return rocisa::DataType::Float8_fnuz;
        case tilewright::DataType::BFloat8_fnuz:
            return rocisa::DataType::BFloat8_fnuz;
        case tilewright::DataType::Float8BFloat8_fnuz:
            return rocisa::DataType::Float8BFloat8_fnuz;
        case tilewright::DataType::BFloat8Float8_fnuz:
            return rocisa::DataType::BFloat8Float8_fnuz;
        case tilewright::DataType::Float8:
            return rocisa::DataType::Float8;
        case tilewright::DataType::BFloat8:
            return rocisa::DataType::BFloat8;
        case tilewright::DataType::Float8BFloat8:
            return rocisa::DataType::Float8BFloat8;
        case tilewright::DataType::BFloat8Float8:
            return rocisa::DataType::BFloat8Float8;
        case tilewright::DataType::Float6:
            return rocisa::DataType::Float6;
        case tilewright::DataType::BFloat6:
            return rocisa::DataType::BFloat6;
        case tilewright::DataType::Float4:
            return rocisa::DataType::Float4;
        default:
            return rocisa::DataType::None;
        }
    }

    inline std::int64_t tilewrightAttributeValue(TileProcessingStrategy strategy)
    {
        switch(strategy)
        {
        case TileProcessingStrategy::None:
            return 0;
        case TileProcessingStrategy::DataParallel:
            return 1;
        case TileProcessingStrategy::StreamK:
            return 2;
        }
        throw std::runtime_error("Invalid TileProcessingStrategy");
    }

    inline std::int64_t tilewrightAttributeValue(StreamK::WorkAssignment assignment)
    {
        switch(assignment)
        {
        case StreamK::WorkAssignment::StaticGrid:
            return 0;
        case StreamK::WorkAssignment::DynamicWorkQueue:
            return 1;
        case StreamK::WorkAssignment::Hybrid:
            return 2;
        }
        throw std::runtime_error("Invalid WorkAssignment");
    }

    // Asks for every cache line of the `bytes` bytes at `p` without waiting
    // for any. A prefetch never faults and changes no value.
    inline void prefetchLines(void const* p, size_t bytes) noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        if(p == nullptr || bytes == 0)
            return;
        auto const end = reinterpret_cast<std::uintptr_t>(p) + bytes;
        for(auto at = reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t{63}; at < end; at += 64)
            __builtin_prefetch(reinterpret_cast<void const*>(at));
#else
        (void)p;
        (void)bytes;
#endif
    }

    /**
     * Storage from tilewright::allocate_huge_pages, on transparent huge pages
     * where the system has them: for what a ranking reads on every call.
     */
    template <typename T>
    struct HugePageAllocator
    {
        using value_type = T;

        HugePageAllocator() = default;
        template <typename U>
        HugePageAllocator(HugePageAllocator<U> const&) noexcept
        {
        }

        T* allocate(size_t n)
        {
            return static_cast<T*>(tilewright::allocate_huge_pages(n * sizeof(T)));
        }

        void deallocate(T* p, size_t n) noexcept
        {
            tilewright::free_huge_pages(p, n * sizeof(T));
        }

        template <typename U>
        bool operator==(HugePageAllocator<U> const&) const noexcept
        {
            return true;
        }

        template <typename U>
        bool operator!=(HugePageAllocator<U> const&) const noexcept
        {
            return false;
        }
    };

    /**
     * The problem and device of the ranking in progress on this thread. The
     * launch plans that ranking asks for are those of this problem on this
     * device.
     */
    template <typename MyProblem>
    class TilewrightLaunchScope
    {
    public:
        TilewrightLaunchScope(MyProblem const& problem, Hardware const& hardware)
            : m_problem(problem)
            , m_hardware(hardware)
            , m_id(++counter())
            , m_previous(current())
        {
            current() = this;
        }

        ~TilewrightLaunchScope()
        {
            current() = m_previous;
        }

        TilewrightLaunchScope(TilewrightLaunchScope const&)            = delete;
        TilewrightLaunchScope& operator=(TilewrightLaunchScope const&) = delete;

        static TilewrightLaunchScope const* active() noexcept
        {
            return current();
        }

        MyProblem const& problem() const noexcept
        {
            return m_problem;
        }

        Hardware const& hardware() const noexcept
        {
            return m_hardware;
        }

        // Distinct for every scope of the thread.
        std::uint64_t id() const noexcept
        {
            return m_id;
        }

    private:
        static TilewrightLaunchScope*& current() noexcept
        {
            static thread_local TilewrightLaunchScope* scope = nullptr;
            return scope;
        }

        static std::uint64_t& counter() noexcept
        {
            static thread_local std::uint64_t count = 0;
            return count;
        }

        MyProblem const&       m_problem;
        Hardware const&        m_hardware;
        std::uint64_t          m_id;
        TilewrightLaunchScope* m_previous;
    };

    /**
     * TensileLite's launch of the kernels of a tilewright pool (pool position i
     * is solutions[i]), as the plans that MLREC_v3 models read: the grid, the
     * work assignment and the partial-tile reduction resolvePersistentSettings()
     * launches with, for the problem under the execution context and the
     * default persistent settings of the device. Under the rule version the
     * model records, versions 1 and 2 plan without uniform summation order
     * and with a workspace that holds every partial tile, version 3 with the
     * call's (ExecutionContext::uniform_summation_order and workspace_bytes).
     * The device is the one of the TilewrightLaunchScope of the thread, else
     * the one given here.
     *
     * When followsRule() holds for the kernel and the device, plan() hands
     * what it recorded of each kernel to resolveDefaultPersistentLaunch(), the
     * function resolvePersistentSettings() decides that launch with, and to
     * the uniform-summation-order and workspace steps the two share. A kernel
     * of the spatial-cluster layout it plans under rule version 4 from what
     * it recorded of the kernel, as resolveClusteredStreamKSettings()
     * schedules it (clusterRulePlan()), on such a device. Otherwise it calls
     * resolvePersistentSettings(), as resolvedPlan() does.
     */
    template <typename MySolution>
    class TilewrightLaunch : public tilewright::LaunchModel
    {
    public:
        using MyProblem = typename MySolution::Problem;
        using Scope     = TilewrightLaunchScope<MyProblem>;

        // The newest launch rule version, the last of RULE_VERSIONS of
        // training_pipeline/lib/hipblaslt_launch.py: under every version this
        // class implements, launch_plan() returns the plans this class
        // returns. A model records the version it trained on, and plan()
        // serves it under that version (servedRuleVersion()): version 1
        // reported a partial reduction for every static Stream-K grid that
        // does not divide the tiles, where version 2 reports none for one K
        // iteration per tile, whose workgroups split no tile. Version 1's
        // launch_plan() also took another grid than Origami's
        // select_grid_size() (rulePlan() through
        // resolveDefaultPersistentLaunch()) for a static Stream-K launch of
        // batch 1 with one K iteration per tile and more tiles than CUs; the
        // pipeline's scripts/check_launch_plans.py counts such plans of
        // version 1 as a known class. Version 3 plans under the call's uniform
        // summation order and workspace. Version 4 also plans the kernels of
        // the spatial-cluster layout (usesStreamKSpatialCluster()), as
        // resolveClusteredStreamKSettings() schedules them.
        static constexpr int RuleVersion = 4;

        // RULE_VERSION of hipblaslt_launch.py: the version new models train
        // on, but on the architectures ruleVersion() names.
        static constexpr int TrainedRuleVersion = 3;

        // rule_version() of hipblaslt_launch.py: the rule version models of
        // `arch`, a compiler target as logicArch() gives it, train on: 4 for
        // its RULE_4_ARCHS, else TrainedRuleVersion, as its RULE_1_ARCHS, which
        // hold no architecture, say. TilewrightLaunchTest.EachArchTrainsOnItsRuleVersion
        // pins the tables as the pipeline's test does: change them together.
        static int ruleVersion(std::string_view arch) noexcept
        {
            return arch == "gfx1250" ? 4 : TrainedRuleVersion;
        }

        // served_rule_version() of hipblaslt_launch.py: the rule version
        // plan() follows for a model of `arch` that records the launch model
        // `recorded`: the version it records when this class implements it,
        // whatever version `arch` trains on now, else ruleVersion(arch), whose
        // id the tilewright engine compares with the recorded one. An older
        // version keeps the models trained before `arch` moved on servable.
        static int servedRuleVersion(std::string const& arch, std::string const& recorded)
        {
            std::string const prefix = "hipblaslt:" + arch + ":";
            if(recorded.size() == prefix.size() + 1
               && recorded.compare(0, prefix.size(), prefix) == 0 && recorded.back() >= '1'
               && recorded.back() < '1' + RuleVersion)
                return recorded.back() - '0';
            return ruleVersion(arch);
        }

        // What the constructor throws for a rule version this class does not
        // implement, naming the versions it implements. The training
        // pipeline's preflight tells a TensileLite that plans a launch rule
        // version by this text (run_orchestrator.py LAUNCH_RULE_MARKERS):
        // change both with RuleVersion.
        static constexpr char const* RuleVersions
            = "tilewright launch: rule versions 1, 2, 3 and 4 only";

        // Under rule `version`, 0 for ruleVersion(arch); throws
        // std::invalid_argument (RuleVersions) for a version this class does
        // not implement.
        TilewrightLaunch(std::string                              arch,
                         std::vector<std::shared_ptr<MySolution>> solutions,
                         std::shared_ptr<Hardware const>          device  = nullptr,
                         int                                      version = 0)
            : m_arch(std::move(arch))
            , m_solutions(std::move(solutions))
            , m_device(std::move(device))
            , m_ruleVersion(version == 0 ? ruleVersion(m_arch) : version)
        {
            if(m_ruleVersion < 1 || m_ruleVersion > RuleVersion)
                throw std::invalid_argument(RuleVersions);
            m_kernels.reserve(m_solutions.size());
            for(auto const& solution : m_solutions)
                m_kernels.push_back(kernelLaunch(*solution, m_ruleVersion));
            m_clustered.assign(m_solutions.size(), 0);
            for(size_t i = 0; i < m_solutions.size(); ++i)
            {
                auto cluster = clusterLaunch(*m_solutions[i], m_ruleVersion);
                if(!cluster)
                    continue;
                if(m_clusters.empty())
                    m_clusters.resize(m_solutions.size());
                m_clusters[i]  = *cluster;
                m_clustered[i] = 1;
            }
        }

        std::string id() const override
        {
            return "hipblaslt:" + m_arch + ":" + std::to_string(m_ruleVersion);
        }

        // The rule version plan() follows.
        int version() const noexcept
        {
            return m_ruleVersion;
        }

        std::uint64_t launch_key(tilewright::Config const& config) const override
        {
            checkIndex(config.index);
            return m_kernels[config.index].key;
        }

        // launch_key() of training_pipeline/lib/hipblaslt_launch.py under
        // rule versions 1 and 2: FNV-1a 64 over the 8-byte little-endian
        // launch inputs, followed by a sixth value, 1, for a tree-only kernel
        // (treeOnly()).
        static std::uint64_t launchKey(std::array<std::int64_t, 5> const& inputs,
                                       bool                               treeOnly = false)
        {
            std::uint64_t hash = fnv(inputs);
            if(treeOnly)
                hash = fnv(std::array<std::int64_t, 1>{1}, hash);
            return hash;
        }

        // launch_key() of hipblaslt_launch.py under rule `ruleVersion`. From
        // version 3 on, a Stream-K kernel hashes nine values, every kernel
        // input of its plan: its five launch inputs, then whether it is tree
        // only, whether it redistributes per-tile extra iterations (0 for a
        // dynamic queue, which takes whole tiles), its workspaceSizePerElemC
        // and whether it has a static uniform-summation-order obstacle
        // (ContractionSolution::uniformSummationOrderKernelObstacle()). Other
        // kernels keep the keys of versions 1 and 2. From version 4 on, a
        // kernel of the spatial-cluster layout hashes thirteen: the nine, tree
        // only also where getSKReduction() reduces its partials in a tree
        // whatever the problem (clusterTreeOnly()), then the layout, its
        // cluster's x and y and its unit of K (skKGranularity()).
        static std::uint64_t launchKey(MySolution const& solution, int ruleVersion)
        {
            auto const& sm     = solution.sizeMapping;
            auto const  inputs = launchInputs(sm);
            if(ruleVersion < 3 || inputs[0] != 2)
                return launchKey(inputs, treeOnly(solution));
            bool const perTileExtraIters = sm.workAssignment != StreamK::WorkAssignment::DynamicWorkQueue
                                           && solution.internalArgsSupport.perTileExtraIters;
            bool const cluster = ruleVersion >= 4 && solution.usesStreamKSpatialCluster();
            std::array<std::int64_t, 9> const values{
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                inputs[4],
                treeOnly(solution) || (cluster && clusterTreeOnly(solution)) ? 1 : 0,
                perTileExtraIters ? 1 : 0,
                static_cast<std::int64_t>(sm.workspaceSizePerElemC),
                solution.uniformSummationOrderKernelObstacle() != nullptr ? 1 : 0};
            if(!cluster)
                return fnv(values);
            return fnv(
                std::array<std::int64_t, 4>{solution.internalArgsSupport.persistentLoopArgsVersion,
                                            static_cast<std::int64_t>(sm.clusterDim.x),
                                            static_cast<std::int64_t>(sm.clusterDim.y),
                                            static_cast<std::int64_t>(solution.skKGranularity())},
                fnv(values));
        }

        // Whether getSKReduction() reduces the partial tiles of `solution`, a
        // kernel of the spatial-cluster layout, in a tree whatever the problem:
        // its terms of the kernel and its problem type but the hand-written
        // one, which treeOnly() holds.
        static bool clusterTreeOnly(MySolution const& solution)
        {
            auto const& pt = solution.problemType;
            return pt.sparse != 0 || pt.useGradient || pt.useInitialStridesCD
                   || solution.sizeMapping.useSubtileImpl;
        }

        // Whether `solution` is a hand-written Stream-K kernel that can run on
        // a static grid (any work assignment but DynamicWorkQueue): its
        // customKernel names a kernel that was not generated, as kernelLaunch()
        // and ContractionSolution::handwrittenCustomKernel() tell it.
        // resolvePersistentSettings() reduces its partial tiles in a tree only,
        // so its plans can differ from those of a generated kernel with equal
        // launch inputs; launch_inputs() of hipblaslt_launch.py follows its
        // five values with a sixth, 1, that makes it a launch class of its own.
        static bool treeOnly(MySolution const& solution)
        {
            auto const& sm = solution.sizeMapping;
            return !solution.customKernel.name.empty() && !solution.customKernel.generated
                   && sm.isStreamK() && sm.workAssignment != StreamK::WorkAssignment::DynamicWorkQueue;
        }

        // launch_inputs() of hipblaslt_launch.py without its sixth value:
        // (strategy, assignment, atomic, threads, occupancy), with the values
        // plan() does not tell apart made equal.
        static std::array<std::int64_t, 5> launchInputs(SizeMapping const& sizeMapping)
        {
            std::int64_t const strategy
                = tilewrightAttributeValue(sizeMapping.tileProcessingStrategy);
            if(strategy != 1 && strategy != 2)
                return {0, 0, 0, 0, 0};
            std::int64_t threads = 1;
            for(auto const size : {sizeMapping.workGroupSize.x,
                                   sizeMapping.workGroupSize.y,
                                   sizeMapping.workGroupSize.z})
                threads *= std::max<std::int64_t>(size, 0);
            bool const atomic = sizeMapping.streamKAtomic != 0 && strategy == 2;
            return {strategy,
                    tilewrightAttributeValue(sizeMapping.workAssignment),
                    atomic ? 1 : 0,
                    threads,
                    std::max<std::int64_t>(sizeMapping.CUOccupancy, 1)};
        }

        // tilewright's re-rank memo (TW_LEVER_MEMO) may answer a ranking with
        // the scores of the thread's last one when both rank this pool for
        // equal tilewright inputs (problem, hardware, scoring context), which
        // assumes that plan() returns equal plans for both. plan() also reads,
        // of the scope's device, its persistent settings, its CU count and its
        // whole analytical hardware, of which the tilewright hardware holds
        // only the CU count and the LDS and L2 sizes, and, for a kernel it does
        // not plan from its record, the scope's whole problem. TensileLite gives
        // every device it builds the persistent settings it reads once per
        // process, so only devices whose CU count or analytical hardware
        // differ beyond what the tilewright hardware holds can plan
        // differently for equal inputs. A remembered ranking only orders
        // candidates that TensileLite's predicates still check against the
        // call's problem: at worst a call serves another valid kernel than a
        // fresh ranking would. Where the memo's plan check (TW_LEVER_MEMO_CHECK)
        // is compiled, by default in builds with assertions, it asks for the
        // plans again and ranks afresh when one differs.
        tilewright::LaunchPlan plan(tilewright::Config const&           config,
                                    tilewright::Problem const&          problem,
                                    tilewright::ExecutionContext const& context) const override
        {
            checkIndex(config.index);
            Scope const*    scope    = Scope::active();
            Hardware const& hardware = deviceOf(scope);
            auto const&     kernel   = m_kernels[config.index];
            if(kernel.rule)
            {
                if(!kernel.persistent)
                    return {.dynamic_queue = false, .grid_wgs = outputTiles(kernel, problem)};
                DeviceLaunch const device
                    = scope ? scopeDeviceLaunch(*scope) : deviceLaunch(hardware);
                // Version 3 leaves to resolvePersistentSettings() what the
                // record does not hold: the StreamKDP debug setting its
                // workspace fit reads, and a problem with packed free indices,
                // a uniform-summation-order obstacle of its own.
                if(device.rule
                   && (m_ruleVersion < 3
                       || (!device.streamKDP && !(scope && packedFreeIndices(scope->problem())))))
                    return rulePlan(kernel, device, problem, context, m_ruleVersion);
            }
            else if(m_clustered[config.index])
            {
                DeviceLaunch const device
                    = scope ? scopeDeviceLaunch(*scope) : deviceLaunch(hardware);
                if(device.rule)
                {
                    auto const& launchProblem
                        = launchProblemOf(scope,
                                          problem,
                                          context,
                                          m_ruleVersion,
                                          m_solutions[config.index]->problemType.computeType);
                    if(auto const planned
                       = clusterRulePlan(m_clusters[config.index], device, scope, launchProblem))
                        return *planned;
                }
            }
            return resolvedPlan(config.index, scope, hardware, problem, context);
        }

        // Every line of the records plan() reads of the config's kernel
        // (LaunchModel::prefetch); nothing for a pool position plan() would
        // refuse.
        void prefetch(tilewright::Config const& config) const noexcept override
        {
            if(config.index < m_kernels.size())
            {
                prefetchLines(&m_kernels[config.index], sizeof(KernelLaunch));
                if(m_clustered[config.index])
                    prefetchLines(&m_clusters[config.index], sizeof(ClusterLaunch));
            }
        }

        // The plan resolvePersistentSettings() launches with, which plan()
        // returns whatever followsRule() says.
        tilewright::LaunchPlan resolvedPlan(tilewright::Config const&           config,
                                            tilewright::Problem const&          problem,
                                            tilewright::ExecutionContext const& context) const
        {
            checkIndex(config.index);
            Scope const* scope = Scope::active();
            return resolvedPlan(config.index, scope, deviceOf(scope), problem, context);
        }

        // Whether plan() evaluates the launch of the kernel at pool position
        // `index` on `hardware` from its record rather than through
        // resolvePersistentSettings(). It does unless the kernel is laid out
        // in a way the record does not hold (handwritten, packed batch, a
        // persistent kernel with a cluster, an execution policy TensileLite
        // rejects) or the launch reads a setting other than its default: a
        // fixed grid, a grid selection other than k_split_aware or a CU cap
        // among the device's persistent settings, or a debug setting of
        // defaultPersistentLaunchDebug().
        bool followsRule(size_t index, Hardware const& hardware) const
        {
            checkIndex(index);
            auto const& kernel = m_kernels[index];
            return kernel.rule && (!kernel.persistent || deviceLaunch(hardware).rule);
        }

    private:
        // FNV-1a 64 over the 8-byte little-endian `values`, from `hash`.
        template <size_t N>
        static std::uint64_t fnv(std::array<std::int64_t, N> const& values,
                                 std::uint64_t                      hash = 0xcbf29ce484222325ull)
        {
            for(std::int64_t const value : values)
            {
                auto const bits = static_cast<std::uint64_t>(value);
                for(int byte = 0; byte < 8; ++byte)
                {
                    hash ^= (bits >> (8 * byte)) & 0xffu;
                    hash *= 0x100000001b3ull;
                }
            }
            return hash;
        }

        // What plan() and launch_key() read of a kernel. The fields from
        // config to name hold only when `rule` does, and config only for a
        // persistent kernel.
        struct KernelLaunch
        {
            std::uint64_t     key               = 0;
            origami::config_t config            = {};
            std::uint32_t     tileM             = 0;
            std::uint32_t     tileN             = 0;
            std::uint32_t     depthU            = 0;
            std::uint32_t     threads           = 1;
            int               occupancy         = 0;
            StreamK::WorkAssignment    assignment        = StreamK::WorkAssignment::StaticGrid;
            char const*       name              = "";
            bool              persistent        = false;
            bool              batchInGrid       = false;
            bool              streamK           = false;
            bool              atomic            = false;
            bool              perTileExtraIters = false;
            bool              usoStaticObstacle = false;
            bool              rule              = false;
        };

        // What plan() reads of the device and of the debug settings.
        // streamKDP is Debug::useStreamKDataParrallel(), which the workspace
        // fit of a rule version 3 launch and a spatial-cluster schedule
        // read, skFullTiles AMDGPU::skFullTiles, which a spatial-cluster
        // schedule's split reads.
        struct DeviceLaunch
        {
            bool                       rule         = false;
            bool                       streamKDP    = false;
            size_t                     computeUnits = 0;
            origami::hardware_t const* analytical   = nullptr;
            int                        skFullTiles  = 0;
        };

        static KernelLaunch kernelLaunch(MySolution const& solution, int ruleVersion)
        {
            auto const&  sm = solution.sizeMapping;
            KernelLaunch kernel{.key         = launchKey(solution, ruleVersion),
                                .assignment  = sm.workAssignment,
                                .persistent  = sm.isPersistent(),
                                .batchInGrid = !sm.persistentKernelAlongBatch && !sm.packBatchDims,
                                .streamK     = sm.isStreamK(),
                                .atomic      = sm.streamKAtomic != 0,
                                .perTileExtraIters = solution.internalArgsSupport.perTileExtraIters,
                                .usoStaticObstacle
                                = solution.uniformSummationOrderKernelObstacle() != nullptr};

            size_t const threads = sm.workGroupSize.x * sm.workGroupSize.y * sm.workGroupSize.z;
            size_t const limit   = std::numeric_limits<std::uint32_t>::max();
            if(sm.macroTile.x == 0 || sm.macroTile.y == 0 || sm.depthU == 0
               || sm.macroTile.x > limit || sm.macroTile.y > limit || sm.depthU > limit
               || threads > limit || sm.packBatchDims != 0
               || (!solution.customKernel.name.empty() && !solution.customKernel.generated))
                return kernel;
            if(kernel.persistent)
            {
                if(!solution.followsDefaultPersistentLaunch())
                    return kernel;
                try
                {
                    solution.validatePersistentLoopArgsVersion();
                    kernel.config = solution.persistentLaunchConfig();
                }
                catch(std::exception const&)
                {
                    return kernel;
                }
            }
            kernel.tileM     = static_cast<std::uint32_t>(sm.macroTile.x);
            kernel.tileN     = static_cast<std::uint32_t>(sm.macroTile.y);
            kernel.depthU    = static_cast<std::uint32_t>(sm.depthU);
            kernel.threads   = static_cast<std::uint32_t>(threads);
            kernel.occupancy = sm.CUOccupancy;
            kernel.name      = solution.kernelName.c_str();
            kernel.rule      = true;
            return kernel;
        }

        // rulePlan() passes the default debug settings, and the CU budget as
        // ContractionProblem::setSmCountTarget() keeps it.
        static DeviceLaunch deviceLaunch(Hardware const& hardware)
        {
            if(!hasDefaultPersistentSettings(hardware) || !defaultPersistentLaunchDebug().unset())
                return {};
            auto const& device = static_cast<hip::HipAMDGPU const&>(hardware);
            return {.rule         = true,
                    .streamKDP    = Debug::Instance().useStreamKDataParrallel(),
                    .computeUnits = static_cast<size_t>(device.computeUnitCount),
                    .analytical   = device.analyticalHardware.get(),
                    .skFullTiles  = device.skFullTiles};
        }

        // deviceLaunch() of the scope's device, reused by the plans of one
        // ranking.
        static DeviceLaunch scopeDeviceLaunch(Scope const& scope)
        {
            static thread_local std::uint64_t id = 0;
            static thread_local DeviceLaunch  device;
            if(id != scope.id())
            {
                device = deviceLaunch(scope.hardware());
                id     = scope.id();
            }
            return device;
        }

        Hardware const& deviceOf(Scope const* scope) const
        {
            if(scope)
                return scope->hardware();
            if(m_device == nullptr)
                throw std::logic_error("tilewright launch: no device to plan the launch for");
            return *m_device;
        }

        // getNumTiles() of a kernel without packed batch dimensions, with the
        // batch.
        static size_t outputTiles(KernelLaunch const& kernel, tilewright::Problem const& problem)
        {
            return CeilDivide(problem.size.m, size_t{kernel.tileM})
                   * CeilDivide(problem.size.n, size_t{kernel.tileN}) * problem.batch;
        }

        // A grid that does not divide the tiles splits some of them, but for
        // one K iteration per tile, where every workgroup ends on a tile's
        // edge (streamKStraddlesTiles() of ContractionSolution.cpp): rule
        // version 1 reported a partial reduction there too.
        static tilewright::LaunchPlan launchPlan(KernelLaunch const&  kernel,
                                                 StreamK::WorkAssignment       effectiveWorkAssignment,
                                                 size_t               grid,
                                                 size_t               tiles,
                                                 size_t               itersPerTile,
                                                 origami::reduction_t reduction,
                                                 int                  ruleVersion)
        {
            bool const dynamic   = effectiveWorkAssignment == StreamK::WorkAssignment::DynamicWorkQueue;
            bool const straddles = itersPerTile > 1 || ruleVersion < 2;
            tilewright::LaunchPlan plan{.dynamic_queue = dynamic, .grid_wgs = grid};
            if(kernel.streamK && !dynamic && grid > 0 && tiles % grid != 0 && straddles)
                plan.partial_reduction = kernel.atomic ? tilewright::PartialReduction::Atomic
                                         : reduction == origami::reduction_t::parallel
                                             ? tilewright::PartialReduction::Parallel
                                             : tilewright::PartialReduction::Tree;
            return plan;
        }

        // Whether `problem` packs more than one free index into an operand's
        // dimension, which uniform summation order refuses parallel reduction
        // for (streamKUniformSummationOrderObstacle()).
        static bool packedFreeIndices(MyProblem const& problem)
        {
            return problem.freeIndicesA().size() > 1 || problem.freeIndicesB().size() > 1;
        }

        // resolvePersistentSettings() of a persistent kernel whose `rule` holds,
        // on a device whose `rule` holds, under rule `ruleVersion`.
        static tilewright::LaunchPlan rulePlan(KernelLaunch const&                 kernel,
                                               DeviceLaunch const&                 device,
                                               tilewright::Problem const&          problem,
                                               tilewright::ExecutionContext const& context,
                                               int                                 ruleVersion)
        {
            size_t const tiles            = outputTiles(kernel, problem);
            auto const   computeInputType = problem.mi_dtype == tilewright::DataType::XFloat32
                                                ? problem.a_dtype
                                                : problem.mi_dtype;

            DefaultPersistentLaunchInputs inputs;
            inputs.m                = problem.size.m;
            inputs.n                = problem.size.n;
            inputs.k                = problem.size.k;
            inputs.batch            = problem.batch;
            inputs.transA           = problem.a_transpose == tilewright::Transpose::T;
            inputs.transB           = problem.b_transpose == tilewright::Transpose::T;
            inputs.aType            = tilewrightToRocisaDatatype(problem.a_dtype);
            inputs.bType            = tilewrightToRocisaDatatype(problem.b_dtype);
            inputs.computeInputType = tilewrightToRocisaDatatype(computeInputType);
            inputs.tiles            = tiles;
            inputs.itersPerTile     = CeilDivide(problem.size.k, size_t{kernel.depthU});
            inputs.workspaceSize
                = ruleVersion >= 3 ? context.workspace_bytes : std::numeric_limits<size_t>::max();
            inputs.smCountTarget = static_cast<int>(
                std::min<size_t>(context.cu_budget, std::numeric_limits<int>::max()));
            inputs.schedulingMode        = schedulingMode(context.schedule);
            inputs.kernel                = &kernel.config;
            inputs.threads               = kernel.threads;
            inputs.occupancy             = kernel.occupancy;
            inputs.workAssignment        = kernel.assignment;
            inputs.streamK               = kernel.streamK;
            inputs.atomic                = kernel.atomic;
            inputs.kernelName            = kernel.name;
            inputs.hardware              = device.analytical;
            inputs.computeUnits          = device.computeUnits;
            inputs.uniformSummationOrder = ruleVersion >= 3 && context.uniform_summation_order;
            inputs.perTileExtraIters     = kernel.perTileExtraIters;
            inputs.usoStaticObstacle     = kernel.usoStaticObstacle;

            auto launch = resolveDefaultPersistentLaunch(inputs);
            // Version 3: the workspace fit resolveStreamKSettings() applies
            // after it (StreamKDP is off here: plan() leaves it to
            // resolvePersistentSettings()).
            if(ruleVersion >= 3 && kernel.streamK)
                PersistentLaunch::streamKWorkspaceFit(launch.grid,
                                                      launch.reduction,
                                                      tiles,
                                                      std::max(size_t{1}, inputs.itersPerTile),
                                                      size_t{kernel.tileM} * kernel.tileN
                                                          * kernel.config.workspace_size_per_elem_c,
                                                      inputs.workspaceSize,
                                                      false,
                                                      false);
            return launchPlan(kernel,
                              launch.effectiveWorkAssignment,
                              launch.grid,
                              tiles,
                              inputs.itersPerTile,
                              launch.reduction,
                              ruleVersion);
        }

        tilewright::LaunchPlan resolvedPlan(size_t                              index,
                                            Scope const*                        scope,
                                            Hardware const&                     hardware,
                                            tilewright::Problem const&          problem,
                                            tilewright::ExecutionContext const& context) const
        {
            auto const& solution      = *m_solutions[index];
            auto const& kernel        = m_kernels[index];
            auto const& launchProblem = launchProblemOf(
                scope, problem, context, m_ruleVersion, solution.problemType.computeType);
            if(!kernel.persistent)
            {
                size_t tiles = launchProblem.getNumTiles(solution.sizeMapping, 1);
                // getNumTiles leaves the batch out of a non-persistent launch,
                // which takes it as the grid's z dimension.
                if(kernel.batchInGrid)
                    for(size_t i = 0; i < launchProblem.batchIndices().size(); ++i)
                        tiles *= launchProblem.batchSize(i);
                return {.dynamic_queue = false, .grid_wgs = tiles};
            }

            auto const launch = solution.resolvePersistentSettings(launchProblem, hardware);
            if(m_ruleVersion >= 4 && launch.clusterSchedule.enabled)
                return clusterPlan(launch.clusterSchedule);
            return launchPlan(kernel,
                              launch.effectiveWorkAssignment,
                              launch.grid,
                              launch.totalTiles,
                              launchProblem.getItersPerTile(solution.sizeMapping),
                              launch.reduction,
                              m_ruleVersion);
        }

        // The plan of a launch of the spatial-cluster layout from rule version
        // 4 on: the physical workgroups of its logical clusters, and the
        // reduction of its schedule, none where every cluster takes whole
        // blocks.
        static tilewright::LaunchPlan clusterPlan(StreamK::ClusterSchedule const& cluster)
        {
            return clusterPlan(cluster.physicalGrid,
                               cluster.wholeBlocksOnly,
                               cluster.parallelSplits,
                               cluster.partialSlots);
        }

        static tilewright::LaunchPlan clusterPlan(size_t   physicalGrid,
                                                  bool     wholeBlocksOnly,
                                                  uint32_t parallelSplits,
                                                  size_t   partialSlots)
        {
            tilewright::LaunchPlan plan{.dynamic_queue = false, .grid_wgs = physicalGrid};
            if(wholeBlocksOnly)
                return plan;
            if(parallelSplits >= 2)
                plan.partial_reduction = tilewright::PartialReduction::Parallel;
            else if(partialSlots > 0)
                plan.partial_reduction = tilewright::PartialReduction::Tree;
            return plan;
        }

        // What resolveClusteredStreamKSettings() reads of a kernel of the
        // spatial-cluster layout, of its own and through getSKReduction(),
        // calculateGrid() (for a kernel that packs no batch dimension) and
        // selectStaticGrid().
        struct ClusterLaunch
        {
            // makeOrigamiConfig() with the workspace selectStaticGrid() gives a
            // spatial-cluster launch, for a launch of tree reduction.
            origami::config_t gridTree          = {};
            size_t            tileM             = 0;
            size_t            tileN             = 0;
            size_t            depthU            = 0;
            size_t            clusterX          = 0;
            size_t            clusterY          = 0;
            size_t            workGroupX        = 0;
            size_t            workGroupY        = 0;
            size_t            workGroupZ        = 0;
            size_t            workspacePerElemC = 0;
            size_t            kGranularity      = 1;
            int               occupancy         = 0;
            // getSKReduction()'s terms of the kernel and its problem type that
            // reduce in a tree whatever the problem.
            bool treeOnly = false;
            // uniformSummationOrderKernelObstacle() objects.
            bool usoObstacle       = false;
            bool perTileExtraIters = false;
        };

        // The record of a kernel of the spatial-cluster layout whose
        // descriptor validates and that packs no batch dimension, under rule
        // version 4 or later (clusterPlan() of its schedule); none for any
        // other kernel.
        static std::optional<ClusterLaunch> clusterLaunch(MySolution const& solution,
                                                          int               ruleVersion)
        {
            auto const& sm = solution.sizeMapping;
            if(ruleVersion < 4 || !sm.isStreamK() || !solution.usesStreamKSpatialCluster()
               || sm.packBatchDims != 0 || sm.macroTile.x == 0 || sm.macroTile.y == 0
               || sm.depthU == 0)
                return std::nullopt;
            try
            {
                solution.validatePersistentLoopArgsVersion();
                solution.validatePersistentLoopArgs();
            }
            catch(std::exception const&)
            {
                return std::nullopt;
            }
            auto const&   pt = solution.problemType;
            ClusterLaunch kernel;
            kernel.gridTree                           = makeOrigamiConfig(solution);
            kernel.gridTree.workspace_size            = std::numeric_limits<size_t>::max();
            kernel.gridTree.workspace_size_per_elem_c = sm.workspaceSizePerElemC;
            kernel.gridTree.reduction_strategy        = origami::reduction_t::tree;
            kernel.tileM                              = static_cast<size_t>(sm.macroTile.x);
            kernel.tileN                              = static_cast<size_t>(sm.macroTile.y);
            kernel.depthU                             = static_cast<size_t>(sm.depthU);
            kernel.clusterX                           = sm.clusterDim.x;
            kernel.clusterY                           = sm.clusterDim.y;
            kernel.workGroupX                         = sm.workGroupSize.x;
            kernel.workGroupY                         = sm.workGroupSize.y;
            kernel.workGroupZ                         = sm.workGroupSize.z;
            kernel.workspacePerElemC                  = sm.workspaceSizePerElemC;
            kernel.kGranularity                       = solution.skKGranularity();
            kernel.occupancy                          = sm.CUOccupancy;
            kernel.treeOnly = solution.handwrittenCustomKernel() || pt.sparse || pt.useGradient
                              || sm.useSubtileImpl || pt.useInitialStridesCD;
            kernel.usoObstacle       = solution.uniformSummationOrderKernelObstacle() != nullptr;
            kernel.perTileExtraIters = solution.internalArgsSupport.perTileExtraIters;
            return kernel;
        }

        // What resolveClusteredStreamKSettings() reads of a launch problem, the
        // same for every kernel: the shapes getSKReduction() and
        // selectStaticGrid() hand origami, calculateGrid()'s work items before
        // the macro tile (transposed as it transposes them) and the checked
        // product of the bound sizes. Not `ok` where every kernel's schedule
        // would throw (an overflow, a value past its 32-bit argument) or the
        // problem is grouped.
        struct ClusterProblem
        {
            bool               ok          = false;
            bool               strided     = false;
            bool               uso         = false;
            bool               packedFree  = false;
            bool               outputFits  = false;
            size_t             itemsX      = 0;
            size_t             itemsY      = 0;
            size_t             batches     = 0;
            size_t             k           = 0;
            size_t             workspace   = 0;
            size_t             outputBytes = 0;
            origami::problem_t reductionShape{};
            origami::problem_t gridShape{};
        };

        static ClusterProblem clusterProblem(MyProblem const& problem)
        {
            ClusterProblem view;
            if(problem.groupedGemm())
                return view;
            bool       fits = true;
            auto const mul  = [&fits](size_t a, size_t b) {
                if(b != 0 && a > std::numeric_limits<size_t>::max() / b)
                    fits = false;
                return a * b;
            };
            size_t x = 1, y = 1, z = 1, batch = 1, itemsX = 1, itemsY = 1, batches = 1, k = 1;
            for(size_t i = 0; i < problem.freeIndicesA().size(); ++i)
            {
                x *= problem.freeSizeA(i);
                itemsX = mul(itemsX, problem.freeSizeA(i));
            }
            for(size_t i = 0; i < problem.freeIndicesB().size(); ++i)
            {
                y *= problem.freeSizeB(i);
                itemsY = mul(itemsY, problem.freeSizeB(i));
            }
            for(size_t i = 0; i < problem.boundIndices().size(); ++i)
            {
                z *= problem.boundSize(i);
                k = mul(k, problem.boundSize(i));
            }
            for(size_t i = 0; i < problem.batchIndices().size(); ++i)
            {
                batch *= problem.batchSize(i);
                batches = mul(batches, problem.batchSize(i));
            }
            if(problem.transposeC01())
                std::swap(itemsX, itemsY);
            size_t const limit = std::numeric_limits<uint32_t>::max();
            if(!fits || itemsX > limit || itemsY > limit || batches > limit || k > limit)
                return view;
            auto const& params        = problem.getParams();
            int const   smCountTarget = params.smCountTarget();
            view.strided    = problem.batchMode() == MyProblem::BATCHMODE::STRIDED;
            view.uso        = params.uniformSummationOrder() != 0;
            view.packedFree = problem.freeIndicesA().size() > 1 || problem.freeIndicesB().size() > 1;
            view.itemsX     = itemsX;
            view.itemsY     = itemsY;
            view.batches    = batches;
            view.k          = k;
            view.workspace  = problem.workspaceSize();
            view.outputBytes
                = mul(problem.d().totalLogicalElements(), problem.computeTypeElementSize());
            view.outputFits     = fits;
            view.reductionShape = {
                .size    = {x, y, z},
                .batch   = batch,
                .num_cus = static_cast<size_t>(smCountTarget),
            };
            view.gridShape = {
                .size        = {x, y, z},
                .batch       = batch,
                .num_cus     = smCountTarget > 0 ? static_cast<size_t>(smCountTarget) : 0,
                .a_transpose = problem.transA() ? origami::transpose_t::T : origami::transpose_t::N,
                .b_transpose = problem.transB() ? origami::transpose_t::T : origami::transpose_t::N,
                .a_dtype     = datatypeToAnalyticalDatatype(problem.a().dataType()),
                .b_dtype     = datatypeToAnalyticalDatatype(problem.b().dataType()),
                .mi_dtype    = datatypeToAnalyticalDatatype(problem.computeInputTypeA()),
            };
            view.ok = true;
            return view;
        }

        // clusterProblem() of the scope's launch problem, reused by the plans
        // of one ranking. launchProblemOf() rewrites its copy for a context
        // only in the four settings compared here.
        static ClusterProblem const& scopeClusterProblem(Scope const& scope, MyProblem const& problem)
        {
            struct Cached
            {
                std::uint64_t    scope         = 0;
                MyProblem const* problem       = nullptr;
                size_t           workspace     = 0;
                int              uso           = 0;
                int              smCountTarget = 0;
                int              scheduling    = 0;
                ClusterProblem   view;
            };
            static thread_local Cached cached;
            auto const&                params = problem.getParams();
            if(cached.scope != scope.id() || cached.problem != &problem
               || cached.workspace != problem.workspaceSize()
               || cached.uso != static_cast<int>(params.uniformSummationOrder())
               || cached.smCountTarget != params.smCountTarget()
               || cached.scheduling != params.streamKTileSchedulingMode())
            {
                cached.scope         = 0;
                cached.view          = clusterProblem(problem);
                cached.scope         = scope.id();
                cached.problem       = &problem;
                cached.workspace     = problem.workspaceSize();
                cached.uso           = static_cast<int>(params.uniformSummationOrder());
                cached.smCountTarget = params.smCountTarget();
                cached.scheduling    = params.streamKTileSchedulingMode();
            }
            return cached.view;
        }

        // The plan of resolveClusteredStreamKSettings() for `problem` (the
        // launch problem resolvedPlan() hands it) on a device whose `rule`
        // holds, from the kernel's record: its getSKReduction(), its geometry
        // (calculateGrid()), the grid of selectStaticGrid() for a device's
        // default persistent settings, and the schedule, each step as that
        // function takes it. None where it would throw (an overflow, a grouped
        // problem, a grid limit): resolvePersistentSettings() then plans it.
        static std::optional<tilewright::LaunchPlan> clusterRulePlan(ClusterLaunch const& kernel,
                                                                     DeviceLaunch const&  device,
                                                                     Scope const*         scope,
                                                                     MyProblem const&     problem)
        {
            if(device.computeUnits == 0 || device.analytical == nullptr)
                return std::nullopt;
            try
            {
                if(scope == nullptr)
                {
                    ClusterProblem const view = clusterProblem(problem);
                    if(!view.ok)
                        return std::nullopt;
                    return clusterSchedulePlan(kernel, device, view);
                }
                ClusterProblem const& view = scopeClusterProblem(*scope, problem);
                if(!view.ok)
                    return std::nullopt;
                return clusterSchedulePlan(kernel, device, view);
            }
            catch(std::exception const&)
            {
                return std::nullopt;
            }
        }

        static std::optional<tilewright::LaunchPlan> clusterSchedulePlan(ClusterLaunch const&  kernel,
                                                                         DeviceLaunch const&   device,
                                                                         ClusterProblem const& view)
        {
            bool       fits = true;
            auto const mul  = [&fits](size_t a, size_t b) {
                if(b != 0 && a > std::numeric_limits<size_t>::max() / b)
                    fits = false;
                return a * b;
            };
            auto const fits32 = [](size_t value) {
                return value <= std::numeric_limits<uint32_t>::max();
            };

            // getSKReduction()
            auto reduction = origami::reduction_t::tree;
            if(!kernel.treeOnly && view.strided)
            {
                origami::config_t const config = {
                    .mt = {kernel.tileM, kernel.tileN, kernel.depthU},
                };
                reduction = origami::streamk::select_reduction(view.reductionShape,
                                                               *device.analytical,
                                                               config,
                                                               origami::grid_selection_t::k_split_aware);
                if(view.uso
                   && !(reduction == origami::reduction_t::parallel && !kernel.usoObstacle
                        && !view.packedFree))
                    reduction = origami::reduction_t::tree;
            }

            // spatialClusterGeometry()
            size_t const tilesX      = view.itemsX / kernel.tileM + (view.itemsX % kernel.tileM != 0);
            size_t const tilesY      = view.itemsY / kernel.tileN + (view.itemsY % kernel.tileN != 0);
            size_t const totalTiles  = mul(mul(tilesX, tilesY), view.batches);
            size_t const blocksM     = tilesX / kernel.clusterX + (tilesX % kernel.clusterX != 0);
            size_t const blocksN     = tilesY / kernel.clusterY + (tilesY % kernel.clusterY != 0);
            size_t const blocks      = mul(mul(blocksM, blocksN), view.batches);
            size_t const clusterSize = mul(kernel.clusterX, kernel.clusterY);
            if(!fits || !fits32(totalTiles))
                return std::nullopt;
            size_t const k     = view.k;
            size_t const iters = std::max(size_t{1}, k / kernel.depthU + (k % kernel.depthU != 0));
            size_t const totalIters = mul(blocks, iters);
            if(!fits || !fits32(totalIters))
                return std::nullopt;
            if(blocks == 0)
                return clusterPlan(0, true, 1, 0);

            // getPersistentGridImpl() through selectStaticGrid()
            origami::config_t        withReduction;
            origami::config_t const* config = &kernel.gridTree;
            if(reduction != origami::reduction_t::tree)
            {
                withReduction                    = kernel.gridTree;
                withReduction.reduction_strategy = reduction;
                config                           = &withReduction;
            }
            size_t const selectedGrid = origami::streamk::select_grid_size(
                view.gridShape, *device.analytical, *config, origami::grid_selection_t::k_split_aware);

            // The schedule
            bool const   wholeTileGrid = selectedGrid == totalTiles;
            size_t const blockPeers    = mul(blocks, clusterSize);
            if(!fits)
                return std::nullopt;
            size_t physicalBudget = wholeTileGrid ? blockPeers : selectedGrid;
            if(reduction == origami::reduction_t::parallel && selectedGrid > totalTiles)
                physicalBudget = mul(blockPeers, std::min(selectedGrid / totalTiles, iters));
            else if(selectedGrid > totalTiles)
                physicalBudget = std::max(physicalBudget, blockPeers);
            size_t const threads
                = mul(mul(kernel.workGroupX, kernel.workGroupY), kernel.workGroupZ);
            size_t const residentBudget
                = mul(device.computeUnits, static_cast<size_t>(std::max(kernel.occupancy, 1)));
            if(!fits || threads == 0)
                return std::nullopt;
            size_t const launchLimit = std::numeric_limits<uint32_t>::max() / threads;
            size_t const maxPhysical
                = wholeTileGrid ? launchLimit
                                : std::min({launchLimit, size_t{StreamKFlagElements}, residentBudget});
            if(maxPhysical < clusterSize)
                return std::nullopt;
            physicalBudget = std::max(physicalBudget, clusterSize);
            size_t grid
                = std::min({physicalBudget / clusterSize, maxPhysical / clusterSize, totalIters});

            bool       wholeBlocksOnly = false;
            uint32_t   parallelSplits  = 1;
            size_t     partialSlots    = 0;
            auto const wholeBlocks     = [&] {
                reduction       = origami::reduction_t::tree;
                wholeBlocksOnly = true;
                grid            = std::min(grid, blocks);
            };
            if(reduction == origami::reduction_t::parallel && k != 0 && !device.streamKDP)
            {
                size_t const factor = std::min(grid / blocks, iters);
                if(factor >= 2)
                {
                    grid = mul(blocks, factor);
                    if(!view.outputFits)
                        return std::nullopt;
                    size_t const ideal = mul(view.outputBytes, factor);
                    if(!fits)
                        return std::nullopt;
                    if(ideal <= view.workspace)
                    {
                        parallelSplits = static_cast<uint32_t>(factor);
                        partialSlots   = mul(totalTiles, factor);
                    }
                    else
                        wholeBlocks();
                    size_t const physicalGrid = mul(grid, clusterSize);
                    if(!fits)
                        return std::nullopt;
                    return clusterPlan(physicalGrid, wholeBlocksOnly, parallelSplits, partialSlots);
                }
                reduction = origami::reduction_t::tree;
            }
            if(k == 0 || device.streamKDP || wholeTileGrid)
                wholeBlocks();
            else
            {
                int const fullTiles = static_cast<int>(
                    std::min(static_cast<size_t>(std::max(device.skFullTiles, 0)), blocks / grid));
                auto split = StreamK::Static::computeSplit(
                    blocks, iters, grid, fullTiles, false, kernel.kGranularity);
                if(view.uso
                   && !StreamK::Static::isRowUniform(split,
                                                     blocks,
                                                     iters,
                                                     grid,
                                                     kernel.perTileExtraIters,
                                                     true,
                                                     kernel.kGranularity))
                {
                    size_t factor = grid / blocks;
                    while(factor >= 2 && (iters % factor != 0 || iters / factor < 8))
                        --factor;
                    if(factor >= 2)
                    {
                        grid = mul(blocks, factor);
                        if(!fits)
                            return std::nullopt;
                        split = StreamK::Static::computeSplit(
                            blocks, iters, grid, 0, false, kernel.kGranularity);
                    }
                    else
                    {
                        wholeBlocks();
                        split = {};
                    }
                }
                bool const hasPartials
                    = split.extraIters != 0 || split.args.itersPerWG % iters != 0;
                if(!hasPartials)
                    wholeBlocks();
                else if(iters >= (size_t{1} << 16) || split.args.itersPerWG >= (size_t{1} << 16)
                        || totalIters >= (size_t{1} << 24))
                    wholeBlocks();
                else
                {
                    size_t const slots = mul(grid, clusterSize);
                    size_t const tileBytes
                        = mul(mul(kernel.tileM, kernel.tileN), kernel.workspacePerElemC);
                    if(!fits || tileBytes == 0)
                        return std::nullopt;
                    size_t const ideal = mul(slots, tileBytes);
                    if(!fits)
                        return std::nullopt;
                    if(ideal > view.workspace)
                        wholeBlocks();
                    else
                        partialSlots = slots;
                }
            }
            size_t const physicalGrid = mul(grid, clusterSize);
            if(!fits)
                return std::nullopt;
            return clusterPlan(physicalGrid, wholeBlocksOnly, parallelSplits, partialSlots);
        }

        void checkIndex(size_t index) const
        {
            if(index >= m_kernels.size())
                throw std::out_of_range("tilewright launch: no kernel at pool position "
                                        + std::to_string(index));
        }

        static bool sameProblem(tilewright::Problem const& a, tilewright::Problem const& b)
        {
            return a.size.m == b.size.m && a.size.n == b.size.n && a.size.k == b.size.k
                   && a.batch == b.batch && a.a_transpose == b.a_transpose
                   && a.b_transpose == b.b_transpose && a.a_dtype == b.a_dtype
                   && a.b_dtype == b.b_dtype && a.c_dtype == b.c_dtype && a.d_dtype == b.d_dtype;
        }

        static MyProblem makeProblem(tilewright::Problem const& p)
        {
            bool const   transA = p.a_transpose == tilewright::Transpose::T;
            bool const   transB = p.b_transpose == tilewright::Transpose::T;
            size_t const m = p.size.m, n = p.size.n, k = p.size.k;
            size_t const lda         = transA ? k : m;
            size_t const ldb         = transB ? n : k;
            auto const   computeType = tilewrightToRocisaDatatype(
                p.mi_dtype == tilewright::DataType::XFloat32 ? p.a_dtype : p.mi_dtype);
            auto problem = MyProblem::GEMM_Strides(transA,
                                                   transB,
                                                   tilewrightToRocisaDatatype(p.a_dtype),
                                                   tilewrightToRocisaDatatype(p.b_dtype),
                                                   tilewrightToRocisaDatatype(p.c_dtype),
                                                   tilewrightToRocisaDatatype(p.d_dtype),
                                                   m,
                                                   n,
                                                   k,
                                                   p.batch,
                                                   lda,
                                                   lda * (transA ? m : k),
                                                   ldb,
                                                   ldb * (transB ? k : n),
                                                   m,
                                                   m * n,
                                                   m,
                                                   m * n,
                                                   0.0);
            problem.setComputeInputTypeA(computeType);
            problem.setComputeInputTypeB(computeType);
            return problem;
        }

        static int schedulingMode(tilewright::Schedule schedule)
        {
            switch(schedule)
            {
            case tilewright::Schedule::Dynamic:
                return 1;
            case tilewright::Schedule::Auto:
                return 2;
            default:
                return 0;
            }
        }

        // Whether `problem` holds the workspace, uniform summation order, CU
        // budget and scheduling mode launchProblemOf() gives its copy for
        // `context` (`uso`, `workspace`).
        static bool holdsLaunchSettings(MyProblem const&                    problem,
                                        tilewright::ExecutionContext const& context,
                                        bool                                uso,
                                        size_t                              workspace)
        {
            auto const& params = problem.getParams();
            return problem.workspaceSize() == workspace
                   && params.uniformSummationOrder() == (uso ? 1 : 0)
                   && params.smCountTarget()
                          == static_cast<int>(std::min<size_t>(
                              context.cu_budget, std::numeric_limits<int>::max()))
                   && params.streamKTileSchedulingMode() == schedulingMode(context.schedule);
        }

        // The scope's problem, or one made from `problem` with the kernel's
        // compute type `computeType` (the scalars' and the partials' type),
        // under `context` as rule `ruleVersion` reads it: versions 1 and 2
        // without uniform summation order and with a workspace that holds
        // every partial tile, version 3 with the context's; reused by the
        // plans of one ranking. One thread can rank with launches of either
        // kind.
        static MyProblem const& launchProblemOf(Scope const*                        scope,
                                                tilewright::Problem const&          problem,
                                                tilewright::ExecutionContext const& context,
                                                int                                 ruleVersion,
                                                rocisa::DataType                    computeType)
        {
            struct Cached
            {
                std::uint64_t            scope = 0;
                tilewright::Problem      problem{};
                rocisa::DataType         computeType = rocisa::DataType::Float;
                size_t                   cuBudget    = 0;
                tilewright::Schedule     schedule    = tilewright::Schedule::Default;
                bool                     uso         = false;
                size_t                   workspace   = 0;
                std::optional<MyProblem> launch;
            };
            static thread_local Cached cached;

            bool const   uso = ruleVersion >= 3 && context.uniform_summation_order;
            size_t const workspace
                = ruleVersion >= 3 ? context.workspace_bytes : std::numeric_limits<size_t>::max();
            // A copy of the scope's problem that would hold the same values is not
            // made.
            if(scope && holdsLaunchSettings(scope->problem(), context, uso, workspace))
                return scope->problem();
            bool const reuse = cached.launch && cached.cuBudget == context.cu_budget
                               && cached.schedule == context.schedule && cached.uso == uso
                               && cached.workspace == workspace
                               && (scope ? cached.scope == scope->id()
                                         : cached.scope == 0 && sameProblem(cached.problem, problem)
                                               && cached.computeType == computeType);
            if(!reuse)
            {
                if(scope)
                    cached.launch = scope->problem();
                else
                {
                    cached.launch = makeProblem(problem);
                    cached.launch->setAlphaType(computeType);
                    cached.launch->setBetaType(computeType);
                }
                cached.scope       = scope ? scope->id() : 0;
                cached.problem     = problem;
                cached.computeType = computeType;
                cached.cuBudget  = context.cu_budget;
                cached.schedule  = context.schedule;
                cached.uso       = uso;
                cached.workspace = workspace;

                auto& launch = *cached.launch;
                launch.setWorkspaceSize(workspace);
                auto& params = launch.setParams();
                params.setUniformSummationOrder(uso);
                params.setSmCountTarget(static_cast<int>(
                    std::min<size_t>(context.cu_budget, std::numeric_limits<int>::max())));
                params.setStreamKTileSchedulingMode(schedulingMode(context.schedule));
            }
            return *cached.launch;
        }

        std::string                              m_arch;
        std::vector<std::shared_ptr<MySolution>> m_solutions;
        // On huge pages: plan() reads the records of the tier's kernels on
        // every ranking, scattered over the pool.
        std::vector<KernelLaunch, HugePageAllocator<KernelLaunch>> m_kernels;
        // Indexed by pool position: whether the kernel has a ClusterLaunch,
        // and the record (empty when no kernel has one).
        std::vector<std::uint8_t>                                    m_clustered;
        std::vector<ClusterLaunch, HugePageAllocator<ClusterLaunch>> m_clusters;
        std::shared_ptr<Hardware const>                            m_device;
        int                                                        m_ruleVersion;
    };

    // What TilewrightRanker does beyond the model's ranking, as the environment
    // sets it (fromEnvironment()). The first four are off unless it turns them
    // on:
    //  * paddedPitchRule (TENSILE_TILEWRIGHT_PADDED_PITCH_RULE=1): a model
    //    without a device envelope (feature catalogs v3 and v4, which read no
    //    leading dimension) ranks the kernels without a cluster ahead of the
    //    clustered ones for a problem whose padding leaves the pitch of A or B
    //    less aligned than its tight one
    //    (TilewrightRanker::paddedPitchMisaligns());
    //  * envelopeCascadeKeys (TENSILE_TILEWRIGHT_ENVELOPE_CASCADE=<keys>):
    //    tilewright::PoolOptions::envelope_cascade_keys, the keys a tier
    //    without a whitelist keeps for the full score on a device outside the
    //    model's device envelope (0: the model's cascade);
    //  * wgpsPerSe (TENSILE_TILEWRIGHT_WGPS_PER_SE=<n>): the largest cluster,
    //    in workgroups, the kernels can place, for a process whose kernels run
    //    on a CU mask or beside another tenant: no config whose cluster holds
    //    more workgroups is ranked, for any model
    //    (tilewright::DeviceDescriptor::wgp_per_se). A clustered launch waits
    //    where the CUs it may use cannot hold a whole cluster;
    //  * cuMasked (HSA_CU_MASK set): the process's queues run on CU masks,
    //    which the ranker does not map to a cluster bound, so without wgpsPerSe
    //    it ranks no clustered config.
    // The other three follow the sidecars a model ships next to its
    // tilewright_index; a variable set to 0 turns each off, and an empty one
    // counts as unset:
    //  * firstPassPrior (TENSILE_TILEWRIGHT_PRIOR): a model that ships a
    //    first-pass prior, `<model>.tilewright.prior`, ranks with it
    //    (tilewright::FirstPassPrior): its cascade keeps the candidates the
    //    prior's first-pass score prefers;
    //  * cellVeto (TENSILE_TILEWRIGHT_VETO): a model that ships a cell veto,
    //    `<model>.tilewright.veto`, ranks without the candidates the veto names
    //    for the cell a problem reaches (tilewright::cell_veto_filter);
    //  * int8FirstPassRows (TENSILE_TILEWRIGHT_INT8_ROWS): the first pass of a
    //    cascade reads the item embeddings at int8
    //    (tilewright::FirstPassRows::Int8); what it keeps is scored as without.
    //    Unset (-1), for a model that ranks with a first-pass prior; set to 1,
    //    for every model (int8RowsFor()).
    struct TilewrightRankerOptions
    {
        bool   paddedPitchRule     = false;
        size_t envelopeCascadeKeys = 0;
        size_t wgpsPerSe           = 0;
        bool   cuMasked            = false;
        bool   firstPassPrior      = true;
        bool   cellVeto            = true;
        int    int8FirstPassRows   = -1;

        // Whether the rankers of a model read int8 first-pass rows, given
        // whether the model ranks with a first-pass prior.
        bool int8RowsFor(bool ranksWithPrior) const
        {
            return int8FirstPassRows < 0 ? ranksWithPrior : int8FirstPassRows != 0;
        }

        static TilewrightRankerOptions fromEnvironment()
        {
            TilewrightRankerOptions options;
            if(char const* rule = std::getenv("TENSILE_TILEWRIGHT_PADDED_PITCH_RULE"))
                options.paddedPitchRule = std::strtol(rule, nullptr, 0) != 0;
            if(char const* keys = std::getenv("TENSILE_TILEWRIGHT_ENVELOPE_CASCADE"))
            {
                long const value            = std::strtol(keys, nullptr, 0);
                options.envelopeCascadeKeys = value > 0 ? static_cast<size_t>(value) : 0;
            }
            if(char const* wgps = std::getenv("TENSILE_TILEWRIGHT_WGPS_PER_SE"))
            {
                long const value  = std::strtol(wgps, nullptr, 0);
                options.wgpsPerSe = value > 0 ? static_cast<size_t>(value) : 0;
            }
            if(char const* mask = std::getenv("HSA_CU_MASK"))
                options.cuMasked = mask[0] != '\0';
            if(char const* prior = std::getenv("TENSILE_TILEWRIGHT_PRIOR"); prior && *prior)
                options.firstPassPrior = std::strtol(prior, nullptr, 0) != 0;
            if(char const* veto = std::getenv("TENSILE_TILEWRIGHT_VETO"); veto && *veto)
                options.cellVeto = std::strtol(veto, nullptr, 0) != 0;
            if(char const* rows = std::getenv("TENSILE_TILEWRIGHT_INT8_ROWS"); rows && *rows)
                options.int8FirstPassRows = std::strtol(rows, nullptr, 0) != 0 ? 1 : 0;
            return options;
        }
    };

    /**
     * Ranks the kernels of a Prediction library with the tilewright model that
     * ships for the library. Each config's index is its pool position.
     *
     * A model can ship a blocklist next to its tilewright_index,
     * `<model>.tilewright.blocklist`, where `<model>` is the name of the model
     * file up to its first '.': the names (ContractionSolution::name()) of
     * kernels that compute wrong results, one per line. The ranker leaves them
     * out of its pool, so a group of configs the model scores as one candidate
     * is served by its first member that is not blocked, and a group whose
     * members are all blocked is no candidate. A name blocks every kernel
     * whose name has its blocklistKey(): builds of TensileLite can spell the
     * name of one kernel differently, and a blocklist written from one build
     * still names the kernel in another.
     *
     * A model trained with kernel guards (tilewright::ModelInfo::kernel_guards)
     * ships with `<model>.tilewright.guards` next to its blocklist: per line a
     * kernel name, a free size (M, the free size of A, or N, that of B) and a
     * minimum. For such a model the ranker keeps a guarded kernel in its pool,
     * also when the blocklist names it, but offers it only for problems whose
     * free sizes reach every minimum of its guards; for any other problem it
     * stands out of the ranking and of the analytical ranking that fills the
     * remaining slots, as a blocked kernel does, so a candidate is served by
     * its next member. A model without the flag never reads the guards: the
     * blocklist leaves its kernels out whole. A flagged model whose guards file
     * is missing or malformed is unusable.
     *
     * A model can ship a first-pass prior next to its blocklist,
     * `<model>.tilewright.prior` (tilewright::FirstPassPrior, the format of
     * tilewright::parse_first_pass_prior), which every ranker of the model
     * ranks with unless TENSILE_TILEWRIGHT_PRIOR=0. Without the file, or with a
     * file that is malformed or fit for another model, the model ranks without
     * one. The rankers of a model that ranks with a prior read int8 first-pass
     * rows unless TENSILE_TILEWRIGHT_INT8_ROWS=0; with
     * TENSILE_TILEWRIGHT_INT8_ROWS=1 those of every model do.
     *
     * A model can ship a cell veto next to its blocklist,
     * `<model>.tilewright.veto` (tilewright::CellVeto, the format of
     * tilewright::parse_cell_veto): unless TENSILE_TILEWRIGHT_VETO=0, every
     * ranker of the model leaves out of a ranking the candidates the veto names
     * for the cell the problem reaches. Without the file, or with a file that
     * is malformed or was built for another model, the model ranks without one.
     */
    class TilewrightRanker
    {
    public:
        // The kernel names a blocklist holds; null for a library without one.
        using Blocklist = std::shared_ptr<const std::unordered_set<std::string>>;

        // A kernel a guards file offers only for problems whose free size
        // `free` (0: M, the free size of A; 1: N, that of B) is at least
        // `minimum`.
        struct Guard
        {
            std::string name;
            int         free    = 0;
            size_t      minimum = 0;
        };
        // The guards a guards file holds, in file order; null for a library
        // without one.
        using Guards = std::shared_ptr<const std::vector<Guard>>;
        // Per pool position, the least M and N its guards admit (0: no guard).
        using GuardBounds = std::array<size_t, 2>;

        using Options = TilewrightRankerOptions;

        // Throws std::invalid_argument for a null model, an invalid attribute
        // name, or a launch model other than the one the model was trained with.
        // `blocked` flags the pool positions `blocklist` left out of `configs`,
        // `unresolved` lists its names that match no kernel of the pool,
        // `library` names the library for warnings, `guarded` holds per pool
        // position the least free sizes `guards` admit (empty: none),
        // `clustered` flags the configs whose kernel launches clusters of more
        // than one tile, which options.paddedPitchRule reads (empty: the rule
        // does not apply), `filter` leaves configs out of each ranking
        // (tilewright::ConfigFilter; null: none) and `prior` chooses what the
        // model's cascade keeps (tilewright::FirstPassPrior; null: none), whose
        // first pass reads int8 rows as options.int8RowsFor() says.
        TilewrightRanker(tilewright::ModelPtr                              model,
                         std::vector<tilewright::Config>                   configs,
                         std::shared_ptr<const tilewright::LaunchModel>    launch     = nullptr,
                         std::string                                       arch       = {},
                         Blocklist                                         blocklist  = nullptr,
                         std::vector<bool>                                 blocked    = {},
                         std::vector<std::string>                          unresolved = {},
                         std::string                                       library    = {},
                         Guards                                            guards     = nullptr,
                         std::vector<GuardBounds>                          guarded    = {},
                         Options                                           options    = {},
                         std::vector<bool>                                 clustered  = {},
                         std::shared_ptr<const tilewright::ConfigFilter>   filter     = nullptr,
                         std::shared_ptr<const tilewright::FirstPassPrior> prior      = nullptr)
            : m_candidates(std::move(model),
                           std::move(configs),
                           tilewright::PoolOptions{.tie_break = tilewright::TieBreak::PoolOrder,
                                                   .launch    = launch,
                                                   .envelope_cascade_keys
                                                   = options.envelopeCascadeKeys,
                                                   .filter           = std::move(filter),
                                                   .first_pass_prior = prior,
                                                   .first_pass_rows
                                                   = options.int8RowsFor(prior != nullptr)
                                                         ? tilewright::FirstPassRows::Int8
                                                         : tilewright::FirstPassRows::Fp32})
            , m_arch(std::move(arch))
            , m_blocklist(std::move(blocklist))
            , m_blocked(std::move(blocked))
            , m_unresolved(std::move(unresolved))
            , m_library(std::move(library))
            , m_launchModel(launch ? launch->id() : std::string())
            , m_guards(std::move(guards))
            , m_guarded(std::move(guarded))
            , m_readsDevice(!tilewright::describe(m_candidates.model()).device_envelope.empty())
            , m_trainingDevice(tilewright::describe(m_candidates.model()).training_device)
        {
            for(size_t i = 0; i < m_guarded.size(); i++)
            {
                if(m_guarded[i][0] != 0 || m_guarded[i][1] != 0)
                    m_guardedPositions.push_back(i);
            }
            m_wgpsPerSe = options.wgpsPerSe != 0 ? options.wgpsPerSe : options.cuMasked ? 1 : 0;
            for(auto const& config : m_candidates.configs())
            {
                size_t workgroups = 1;
                for(auto const& a : config.attributes)
                {
                    if(a.name == "cluster_dim_x" || a.name == "cluster_dim_y"
                       || a.name == "cluster_dim_z")
                        workgroups *= static_cast<size_t>(std::max<std::int64_t>(a.value, 1));
                }
                if(m_smallestCluster == 0 || workgroups < m_smallestCluster)
                    m_smallestCluster = workgroups;
            }
            if(options.paddedPitchRule && !m_readsDevice
               && tilewright::describe(m_candidates.model()).format_version == 3
               && std::find(clustered.begin(), clustered.end(), true) != clustered.end()
               && clustered.size() == m_candidates.configs().size())
                m_clustered = std::move(clustered);
        }

        // Looks up the problem type of the library `logicFile` in the
        // tilewright_index of its directory, for the PCI chip ID of
        // indexChipId(). A row is keyed by libraryProblemTypeKey() of the
        // library's file stem, so that the library files of one problem type
        // that differ in CU-count or chip-ID parts share one model (a file for
        // one CU count leaves its ranking to the file trainedLibrary() names,
        // when it names one). Returns
        // nullptr when no model is listed for the key, or, with a warning,
        // when the listed model cannot be loaded. `modelStem`, when non-null,
        // receives the name of the listed model file up to its first '.',
        // after which its blocklist and guards are named; it is empty when
        // no model is listed.
        static tilewright::ModelPtr loadModel(std::string const& logicFile,
                                              std::string*       modelStem = nullptr)
        {
            return loadModel(logicFile, indexChipId(logicArch(logicFile)), modelStem);
        }

        // As above for a device of PCI chip ID `pciChipId` (0: unknown): the
        // key's row naming that chip ID wins over its row without one.
        static tilewright::ModelPtr loadModel(std::string const& logicFile,
                                              std::uint32_t      pciChipId,
                                              std::string*       modelStem = nullptr)
        {
            if(modelStem != nullptr)
                modelStem->clear();
            if(logicFile.empty())
                return nullptr;

            std::string       dir = ".";
            std::string const key = libraryProblemTypeKey(logicStem(logicFile, &dir));

            std::string error;
            std::string modelFile;
            auto        model
                = tilewright::load_model_by_index(key, dir, pciChipId, &error, &modelFile);
            if(!modelFile.empty() && modelStem != nullptr)
                *modelStem = modelFile.substr(0, modelFile.find('.'));
            if(!model && !error.empty())
                warnUnusable(key, error);
            if(model && pciChipId != 0 && diagnostics())
                std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] " << key << " pci_chip_id=0x"
                          << std::hex << pciChipId << std::dec << std::endl;
            return model;
        }

        // The PCI chip ID that chooses among a tilewright_index's rows for
        // the libraries of `arch`. Parts of gfx1250 that load the same
        // library file can still get different models, by chip ID. On gfx1250
        // it is the chip ID of the calling thread's current device, whose
        // call loads the library; 0, the stem's row without a chip ID, on
        // other architectures (gfx950's chip-specific libraries are files of
        // their own) and whenever HIP cannot tell it.
        //
        // hipBLASLt loads a library file once per process and builds one
        // Hardware per architecture, from the first device of it, so a
        // process whose devices of one architecture differ in chip ID, or in
        // CU count (compute partitions in different modes), ranks every one
        // of them with the model of the device that loaded the library and
        // the CU count of the first device.
        static std::uint32_t indexChipId(std::string const& arch)
        {
            if(arch != "gfx1250")
                return 0;
            int device = -1;
            int chipId = 0;
            if(hipGetDevice(&device) != hipSuccess
               || hipDeviceGetAttribute(&chipId, hipDeviceAttributePciChipId, device) != hipSuccess
               || chipId <= 0 || chipId > std::numeric_limits<std::uint16_t>::max())
                return 0;
            return static_cast<std::uint32_t>(chipId);
        }

        // The library file that serves the devices loading `logicFile`, a
        // file for one CU count, while a model ranks its problem type
        // (trained-library routing). Models are trained on the kernels of the
        // problem type's file without the CU-count part, whose hardware row
        // TensileLite reaches after the CU-count rows: when that file is next
        // to `logicFile`, the Prediction table of `logicFile` gets no ranker
        // and answers no ranking query, and the device is served from it.
        // Returns its stem (libraryWithoutCuCount()); empty when `logicFile`
        // has no CU-count part or that file, with the extension of
        // `logicFile` or as its ".zlib" copy, is not there. Notes a stem it
        // returns on stderr under TILEWRIGHT_DIAG.
        static std::string trainedLibrary(std::string const& logicFile)
        {
            std::string       dir     = ".";
            std::string const stem    = logicStem(logicFile, &dir);
            std::string const trained = libraryWithoutCuCount(stem);
            if(trained == stem)
                return {};

            std::string const name      = std::filesystem::path(logicFile).filename().string();
            std::string       extension = name.substr(std::min(stem.size(), name.size()));
            std::string const zlib      = ".zlib";
            if(extension.size() >= zlib.size()
               && extension.compare(extension.size() - zlib.size(), zlib.size(), zlib) == 0)
                extension.resize(extension.size() - zlib.size());
            std::filesystem::path const file = std::filesystem::path(dir) / (trained + extension);
            std::error_code             ec;
            if(!std::filesystem::is_regular_file(file, ec)
               && !std::filesystem::is_regular_file(file.string() + zlib, ec))
                return {};

            if(diagnostics())
                std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] " << stem << " trained_library=" << trained
                          << std::endl;
            return trained;
        }

        // The blocklist of the model `modelStem` names (the model file's name
        // up to its first '.') in the directory of `logicFile`, next to its
        // tilewright_index: every line but blank ones and those that start with
        // '#', without surrounding blanks. Null when there is no such file;
        // throws std::runtime_error when it cannot be read.
        static Blocklist loadBlocklist(std::string const& logicFile, std::string const& modelStem)
        {
            std::string dir = ".";
            logicStem(logicFile, &dir);
            std::filesystem::path path = std::filesystem::path(dir) / (modelStem + BlocklistSuffix);
            std::error_code       ec;
            if(!std::filesystem::exists(path, ec))
                return nullptr;
            std::ifstream in(path);
            if(!std::filesystem::is_regular_file(path, ec) || !in)
                throw std::runtime_error("cannot read the blocklist " + path.string());
            auto        names = std::make_shared<std::unordered_set<std::string>>();
            std::string line;
            while(std::getline(in, line))
            {
                size_t const first = line.find_first_not_of(" \t\r");
                if(first == std::string::npos || line[first] == '#')
                    continue;
                names->insert(line.substr(first, line.find_last_not_of(" \t\r") + 1 - first));
            }
            if(in.bad())
                throw std::runtime_error("cannot read the blocklist " + path.string());
            return names;
        }

        // The guards file of the model `modelStem` names in the directory of
        // `logicFile`, next to its tilewright_index: every line but blank ones and those that start with
        // '#' holds a kernel name, a free size (M or N) and a minimum of at
        // least 2, separated by blanks; a name and free size appear once. Null
        // when there is no such file; throws std::runtime_error when it cannot
        // be read or a line is malformed.
        static Guards loadGuards(std::string const& logicFile, std::string const& modelStem)
        {
            std::string dir = ".";
            logicStem(logicFile, &dir);
            std::filesystem::path path = std::filesystem::path(dir) / (modelStem + GuardsSuffix);
            std::error_code       ec;
            if(!std::filesystem::exists(path, ec))
                return nullptr;
            std::ifstream in(path);
            if(!std::filesystem::is_regular_file(path, ec) || !in)
                throw std::runtime_error("cannot read the guards " + path.string());
            auto                                  guards = std::make_shared<std::vector<Guard>>();
            std::set<std::pair<std::string, int>> seen;
            std::string                           line;
            for(size_t number = 1; std::getline(in, line); number++)
            {
                size_t const first = line.find_first_not_of(" \t\r");
                if(first == std::string::npos || line[first] == '#')
                    continue;
                std::istringstream fields(line);
                std::string        name, free, minimum, extra;
                fields >> name >> free >> minimum;
                Guard guard{name, free == "N" ? 1 : 0, 0};
                bool  valid = !minimum.empty() && minimum.size() <= 9 && !(fields >> extra)
                             && (free == "M" || free == "N");
                for(char const c : minimum)
                    valid = valid && c >= '0' && c <= '9';
                if(valid)
                    guard.minimum = std::stoul(minimum);
                if(!valid || guard.minimum < 2)
                    throw std::runtime_error("the guards " + path.string() + " line "
                                             + std::to_string(number)
                                             + " is not `<kernel name> <M or N> <minimum of at "
                                               "least 2>`");
                if(!seen.emplace(blocklistKey(guard.name), guard.free).second)
                    throw std::runtime_error("the guards " + path.string() + " line "
                                             + std::to_string(number) + " guards the " + free
                                             + " of " + guard.name + " again");
                guards->push_back(std::move(guard));
            }
            if(in.bad())
                throw std::runtime_error("cannot read the guards " + path.string());
            return guards;
        }

        // The first-pass prior of the model `modelStem` names in the
        // directory of `logicFile`, next to its tilewright_index
        // (tilewright::load_first_pass_prior). Null when there is no such
        // file, and with a warning when it cannot be read, is malformed or was
        // fit for another model (tilewright::first_pass_prior_fits): the
        // model then ranks without a prior.
        static std::shared_ptr<const tilewright::FirstPassPrior>
            loadFirstPassPrior(std::string const&       logicFile,
                               std::string const&       modelStem,
                               tilewright::Model const& model)
        {
            std::string dir = ".";
            logicStem(logicFile, &dir);
            std::filesystem::path const path = std::filesystem::path(dir) / (modelStem + PriorSuffix);
            std::error_code             ec;
            if(!std::filesystem::exists(path, ec))
            {
                if(diagnostics())
                    std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] " << logicStem(logicFile)
                              << " first_pass_prior none (no " << path.string() << ")"
                              << std::endl;
                return nullptr;
            }
            std::string error;
            auto        prior = tilewright::load_first_pass_prior(path.string(), &error);
            if(prior && !tilewright::first_pass_prior_fits(model, *prior, &error))
            {
                error = path.string() + " was fit for another model: " + error;
                prior = nullptr;
            }
            if(!prior)
            {
                std::cerr << "hipBLASLt Warning: the tilewright first-pass prior for "
                          << logicStem(logicFile) << " could not be used (" << error
                          << "); ranking without it.\n";
                return nullptr;
            }
            if(diagnostics())
            {
                size_t weighted = 0;
                for(double const weight : prior->weights)
                    weighted += weight != 0.0 ? 1 : 0;
                std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] " << logicStem(logicFile)
                          << " first_pass_prior=" << path.string() << " features=" << weighted
                          << " scale="
                          << (prior->scale_by == tilewright::FirstPassPrior::Scale::StdE ? "std_e"
                                                                                       : "unit")
                          << "*" << prior->scale << std::endl;
            }
            return prior;
        }

        // The first-pass prior load() read for `model`, which every ranker
        // make() builds of the model ranks with (the bank pool's among them);
        // null when it read none. With `read`, records it as that prior.
        static std::shared_ptr<const tilewright::FirstPassPrior> firstPassPrior(
            tilewright::ModelPtr const&                                      model,
            std::optional<std::shared_ptr<const tilewright::FirstPassPrior>> read = std::nullopt)
        {
            using Entry = std::pair<std::weak_ptr<const tilewright::Model>,
                                    std::shared_ptr<const tilewright::FirstPassPrior>>;
            static std::mutex         mutex;
            static std::vector<Entry> entries;
            std::lock_guard<std::mutex> lock(mutex);
            entries.erase(std::remove_if(entries.begin(),
                                         entries.end(),
                                         [](Entry const& e) { return e.first.expired(); }),
                          entries.end());
            for(Entry& e : entries)
            {
                if(e.first.lock() == model)
                {
                    if(read)
                        e.second = *read;
                    return e.second;
                }
            }
            if(read)
                entries.emplace_back(model, *read);
            return read ? *read : nullptr;
        }

        // The cell veto of the model `modelStem` names in the directory of
        // `logicFile`, next to its tilewright_index (tilewright::load_cell_veto).
        // Null when there is no such file, and with a warning when it cannot be
        // read, is malformed or was built for another model
        // (tilewright::cell_veto_fits): the model then ranks without a veto.
        static std::shared_ptr<const tilewright::CellVeto> loadCellVeto(std::string const& logicFile,
                                                                       std::string const& modelStem,
                                                                       tilewright::Model const& model)
        {
            std::string dir = ".";
            logicStem(logicFile, &dir);
            std::filesystem::path const path = std::filesystem::path(dir) / (modelStem + VetoSuffix);
            std::error_code             ec;
            if(!std::filesystem::exists(path, ec))
            {
                if(diagnostics())
                    std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] " << logicStem(logicFile)
                              << " cell_veto none (no " << path.string() << ")" << std::endl;
                return nullptr;
            }
            std::string error;
            auto        veto = tilewright::load_cell_veto(path.string(), &error);
            if(veto && !tilewright::cell_veto_fits(model, *veto, &error))
            {
                error = path.string() + " was built for another model: " + error;
                veto  = nullptr;
            }
            if(!veto)
            {
                std::cerr << "hipBLASLt Warning: the tilewright cell veto for "
                          << logicStem(logicFile) << " could not be used (" << error
                          << "); ranking without it.\n";
                return nullptr;
            }
            if(diagnostics())
            {
                size_t keys = 0;
                for(auto const& cell : veto->cells)
                    keys += cell.second.size();
                std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] " << logicStem(logicFile)
                          << " cell_veto=" << path.string() << " cells=" << veto->cells.size()
                          << " keys=" << keys << std::endl;
            }
            return veto;
        }

        // The cell veto load() read for `model`, which every ranker make()
        // builds of the model ranks with (the bank pool's among them); null
        // when it read none. With `read`, records it as that veto.
        static std::shared_ptr<const tilewright::CellVeto> cellVeto(
            tilewright::ModelPtr const&                                model,
            std::optional<std::shared_ptr<const tilewright::CellVeto>> read = std::nullopt)
        {
            using Entry = std::pair<std::weak_ptr<const tilewright::Model>,
                                    std::shared_ptr<const tilewright::CellVeto>>;
            static std::mutex         mutex;
            static std::vector<Entry> entries;
            std::lock_guard<std::mutex> lock(mutex);
            entries.erase(std::remove_if(entries.begin(),
                                         entries.end(),
                                         [](Entry const& e) { return e.first.expired(); }),
                          entries.end());
            for(Entry& e : entries)
            {
                if(e.first.lock() == model)
                {
                    if(read)
                        e.second = *read;
                    return e.second;
                }
            }
            if(read)
                entries.emplace_back(model, *read);
            return read ? *read : nullptr;
        }

        // A ranker over `poolSize` kernels of `arch` whose kernel i is
        // solutionAt(i), without the kernels `blocklist` names (blocklistKey())
        // unless `guards` names them too, and with the kernels `guards` names
        // offered only for problems at or above their guards, with its per-cell
        // data built now when `prepare` is set and TENSILE_TILEWRIGHT_PREPARE
        // does not turn that off. `library` names the library in warnings;
        // `options` are those of the environment when it has no value.
        // Throws what the CandidateSet throws.
        template <typename SolutionAt>
        static std::shared_ptr<const TilewrightRanker>
            make(tilewright::ModelPtr   model,
                 size_t                 poolSize,
                 SolutionAt&&           solutionAt,
                 std::string const&     arch,
                 bool                   prepare   = true,
                 Blocklist              blocklist = nullptr,
                 std::string const&     library   = {},
                 Guards                 guards    = nullptr,
                 std::optional<Options> options   = std::nullopt)
        {
            using MySolution = typename std::decay_t<decltype(*solutionAt(0))>;

            auto const                      names = tilewright::attribute_names(*model);
            std::vector<tilewright::Config> configs;
            std::vector<bool>               blocked;
            std::vector<GuardBounds>        guarded;
            // The keys of the blocklist's names, each with whether it matched a
            // kernel of the pool.
            std::unordered_map<std::string, bool> keys;
            if(blocklist)
            {
                for(auto const& name : *blocklist)
                    keys.emplace(blocklistKey(name), false);
            }
            // The keys of the guards' names, each with the least M and N they
            // admit.
            std::unordered_map<std::string, GuardBounds> guardKeys;
            if(guards)
            {
                for(auto const& guard : *guards)
                {
                    size_t& bound = guardKeys[blocklistKey(guard.name)][guard.free];
                    bound         = std::max(bound, guard.minimum);
                }
            }
            configs.reserve(poolSize);
            for(size_t i = 0; i < poolSize; i++)
            {
                if(!keys.empty() || !guardKeys.empty())
                {
                    std::string const name  = blocklistKey(solutionAt(i)->name());
                    auto const        guard = guardKeys.find(name);
                    auto const        key   = keys.find(name);
                    if(key != keys.end())
                        key->second = true;
                    if(guard != guardKeys.end())
                    {
                        guarded.resize(poolSize);
                        guarded[i] = guard->second;
                    }
                    else if(key != keys.end())
                    {
                        blocked.resize(poolSize);
                        blocked[i] = true;
                        continue;
                    }
                }
                auto const& solution = solutionAt(i);
                configs.push_back(makeConfig(solution->sizeMapping, solution->name(), i, &names));
            }
            std::vector<std::string> unresolved;
            if(blocklist)
            {
                for(auto const& name : *blocklist)
                {
                    if(!keys.at(blocklistKey(name)))
                        unresolved.push_back(name);
                }
                std::sort(unresolved.begin(), unresolved.end());
            }

            // A model ranks with the plans of the launch rule version it
            // records (TilewrightLaunch::servedRuleVersion()).
            std::shared_ptr<const tilewright::LaunchModel> launch;
            auto const                                     info = tilewright::describe(*model);
            if(info.format_version >= 3)
            {
                std::vector<std::shared_ptr<MySolution>> solutions;
                solutions.reserve(poolSize);
                for(size_t i = 0; i < poolSize; i++)
                    solutions.push_back(solutionAt(i));
                launch = std::make_shared<const TilewrightLaunch<MySolution>>(
                    arch,
                    std::move(solutions),
                    nullptr,
                    TilewrightLaunch<MySolution>::servedRuleVersion(arch,
                                                                    info.provenance.launch_model));
            }

            static Options const environment = Options::fromEnvironment();
            Options const       chosen      = options.value_or(environment);
            // Whether each config's kernel launches clusters of more than one
            // tile, for the padded-pitch rule.
            std::vector<bool> clustered;
            if(chosen.paddedPitchRule)
            {
                clustered.reserve(configs.size());
                for(auto const& config : configs)
                {
                    auto const& cluster = solutionAt(config.index)->sizeMapping.clusterDim;
                    clustered.push_back(std::max<long long>(cluster.x, 1)
                                            * std::max<long long>(cluster.y, 1)
                                        > 1);
                }
            }
            std::shared_ptr<const tilewright::ConfigFilter> filter;
            std::shared_ptr<const tilewright::FirstPassPrior> prior;
            if(chosen.firstPassPrior)
                prior = firstPassPrior(model);
            if(chosen.cellVeto)
            {
                if(auto const veto = cellVeto(model))
                    filter = tilewright::cell_veto_filter(model, veto, configs);
            }

            auto ranker = std::make_shared<const TilewrightRanker>(std::move(model),
                                                                   std::move(configs),
                                                                   std::move(launch),
                                                                   arch,
                                                                   std::move(blocklist),
                                                                   std::move(blocked),
                                                                   std::move(unresolved),
                                                                   library,
                                                                   std::move(guards),
                                                                   std::move(guarded),
                                                                   chosen,
                                                                   std::move(clustered),
                                                                   std::move(filter),
                                                                   std::move(prior));
            if(prepare && Debug::Instance().tilewrightPrepare())
            {
                auto const start = std::chrono::steady_clock::now();
                ranker->m_candidates.prepare();
                if(Debug::Instance().printDataInit())
                    std::cout << "tilewright: prepared " << poolSize << " kernels in "
                              << std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - start)
                                     .count()
                              << " ms" << std::endl;
            }
            return ranker;
        }

        // Looks up the model of `logicFile` in the tilewright_index of its
        // directory (loadModel()); pool position i is solutions[i], unless the
        // model's blocklist names it, and a model trained with kernel guards
        // is served with the model's guards. Returns nullptr when no model is
        // listed for the library, or, with a warning, when the listed model,
        // the blocklist or the guards a flagged model needs cannot be used.
        template <typename MySolution>
        static std::shared_ptr<const TilewrightRanker>
            load(std::string const&                                              logicFile,
                 std::vector<std::pair<int, std::shared_ptr<MySolution>>> const& solutions)
        {
            std::string modelStem;
            auto        model = loadModel(logicFile, &modelStem);
            return load(std::move(model), logicFile, modelStem, solutions);
        }

        // As above, for the model loadModel(logicFile, &modelStem) returned,
        // prepared as make() prepares.
        template <typename MySolution>
        static std::shared_ptr<const TilewrightRanker>
            load(tilewright::ModelPtr                                            model,
                 std::string const&                                              logicFile,
                 std::string const&                                              modelStem,
                 std::vector<std::pair<int, std::shared_ptr<MySolution>>> const& solutions,
                 bool                                                            prepare = true)
        {
            if(!model)
                return nullptr;

            std::string error;
            try
            {
                Guards guards;
                if(tilewright::describe(*model).kernel_guards)
                {
                    guards = loadGuards(logicFile, modelStem);
                    if(!guards)
                        throw std::runtime_error(
                            "it was trained with kernel guards and there is no " + modelStem
                            + GuardsSuffix);
                }
                static Options const environment = Options::fromEnvironment();
                std::shared_ptr<const tilewright::FirstPassPrior> prior;
                if(environment.firstPassPrior)
                {
                    prior = loadFirstPassPrior(logicFile, modelStem, *model);
                    firstPassPrior(model, prior);
                }
                if(environment.cellVeto)
                    cellVeto(model, loadCellVeto(logicFile, modelStem, *model));
                if(environment.int8RowsFor(prior != nullptr) && diagnostics())
                    std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] " << logicStem(logicFile)
                              << " first_pass_rows=int8" << std::endl;
                return make(
                    std::move(model),
                    solutions.size(),
                    [&](size_t i) -> std::shared_ptr<MySolution> const& {
                        return solutions[i].second;
                    },
                    logicArch(logicFile),
                    prepare,
                    loadBlocklist(logicFile, modelStem),
                    logicStem(logicFile),
                    std::move(guards));
            }
            catch(std::exception const& e)
            {
                error = e.what();
            }
            catch(...)
            {
                error = "unknown exception";
            }
            warnUnusable(logicStem(logicFile), error);
            return nullptr;
        }

        // Whether a library ranked with `model` also ranks its problem type's
        // Equality kernels: as TENSILE_TILEWRIGHT_BANK says, or, when it is
        // unset, when the model was trained on them or reads kernel
        // attributes, which the Equality variants of one tile need to be told
        // apart.
        static bool ranksBank(tilewright::Model const& model)
        {
            int const setting = Debug::Instance().tilewrightBank();
            if(setting >= 0)
                return setting == 1;
            return tilewright::describe(model).bank || !tilewright::attribute_names(model).empty();
        }

        // The TDMInst a solution name spells, its `_TDMI<n>_` token (decimal
        // digits followed by '_' or the end of the name): the bit mask of the
        // operands the tensor data mover loads, bit 0 A and bit 1 B. 0 when
        // the name spells none, or several different values. The training
        // pipeline reads it alike (training_pipeline/lib/dat.py).
        static int tdmInst(std::string_view solutionName)
        {
            constexpr std::string_view token = "_TDMI";
            int                        found = -1;
            for(size_t at = solutionName.find(token); at != std::string_view::npos;
                at        = solutionName.find(token, at + 1))
            {
                size_t end   = at + token.size();
                int    value = 0;
                while(end < solutionName.size() && solutionName[end] >= '0'
                      && solutionName[end] <= '9')
                {
                    // Values past 4 bits name no operand; keep them bounded.
                    value = std::min(value * 10 + (solutionName[end] - '0'), 1 << 16);
                    ++end;
                }
                if(end == at + token.size()
                   || (end < solutionName.size() && solutionName[end] != '_'))
                    continue;
                if(found >= 0 && found != value)
                    return 0;
                found = value;
            }
            return std::max(found, 0);
        }

        // Attaches the attributes listed in `attributeNames`, or all of them
        // when it is null. `solutionName` gives TDMInst (tdmInst()).
        static tilewright::Config makeConfig(SizeMapping const&              sizeMapping,
                                             std::string_view                solutionName,
                                             size_t                          index,
                                             std::vector<std::string> const* attributeNames
                                             = nullptr)
        {
            tilewright::Dim3 const mtSize{
                sizeMapping.macroTile.x, sizeMapping.macroTile.y, sizeMapping.depthU};

            auto const& mi = sizeMapping.matrixInstruction;

            // Same stand-in for dot2 kernels as the origami config.
            tilewright::Dim3 miSize{1, 1, 64};
            if(mi[0] != 0 || mi[1] != 0 || mi[2] != 0)
                miSize = {static_cast<size_t>(mi[0]),
                          static_cast<size_t>(mi[1]),
                          static_cast<size_t>(mi[2])};

            // TensileLite's cache hint ignores TDMInst, which SizeMapping does
            // not hold. A cache hint does not reach the code of an operand the
            // tensor data mover loads, so its cache hint is 0, as the training
            // pipeline reads it (training_pipeline/lib/dat.py); the attributes
            // keep the hints as the logic file gives them.
            int const tdm = tdmInst(solutionName);

            return {
                .mt            = mtSize,
                .mi            = miSize,
                .occupancy     = std::max(sizeMapping.CUOccupancy, 1),
                .cache_hints_a = (tdm & 1) != 0 ? 0 : sizeMapping.cacheHintA(),
                .cache_hints_b = (tdm & 2) != 0 ? 0 : sizeMapping.cacheHintB(),
                .grvw_a        = sizeMapping.grvwA,
                .grvw_b        = sizeMapping.grvwB,
                .gwvw_d        = sizeMapping.gwvwD,
                .index         = index,
                .attributes    = makeAttributes(sizeMapping, attributeNames),
            };
        }

        // The call's CU budget, schedule, uniform summation order and the
        // workspace of the selection (workspaceSize()).
        template <typename MyProblem>
        static tilewright::ExecutionContext executionContext(MyProblem const& problem)
        {
            int const smCountTarget = problem.getParams().smCountTarget();
            return {
                .cu_budget = smCountTarget > 0 ? static_cast<size_t>(smCountTarget) : 0,
                .schedule  = schedule(problem),
                .uniform_summation_order = problem.getParams().uniformSummationOrder() != 0,
                .workspace_bytes         = problem.workspaceSize(),
            };
        }

        // Pool positions of the numSolutions kernels (every kernel when
        // negative) tilewright ranks first for `problem` on `device`, best
        // first; with `everyScored`, every kernel the same ranking scores. A
        // call whose CU budget is outside the model's range is ranked at the
        // nearest budget in it (tilewright::scoring_context) and still runs
        // with its own budget; a call with a schedule the model does not list
        // gets none.
        template <typename MyProblem>
        std::vector<size_t> rank(MyProblem const&      problem,
                                 hip::HipAMDGPU const& device,
                                 int                   numSolutions,
                                 bool                  everyScored = false) const
        {
            size_t m     = 1;
            size_t n     = 1;
            size_t k     = 1;
            size_t batch = 1;
            for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
                m *= problem.freeSizeA(i);
            for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
                n *= problem.freeSizeB(i);
            for(size_t i = 0; i < problem.boundIndices().size(); ++i)
                k *= problem.boundSize(i);
            for(size_t i = 0; i < problem.batchIndices().size(); ++i)
                batch *= problem.batchSize(i);

            tilewright::Problem tilewrightProblem = {
                .size  = {m, n, k},
                .batch = batch,
                .a_transpose
                = problem.transA() ? tilewright::Transpose::T : tilewright::Transpose::N,
                .b_transpose
                = problem.transB() ? tilewright::Transpose::T : tilewright::Transpose::N,
                .a_dtype  = datatypeToTilewrightDatatype(problem.a().dataType()),
                .b_dtype  = datatypeToTilewrightDatatype(problem.b().dataType()),
                .c_dtype  = datatypeToTilewrightDatatype(problem.c().dataType()),
                .d_dtype  = datatypeToTilewrightDatatype(problem.d().dataType()),
                .mi_dtype = problem.f32XdlMathOp() == rocisa::DataType::XFloat32
                                ? tilewright::DataType::XFloat32
                                : datatypeToTilewrightDatatype(problem.computeInputTypeA()),
            };
            setLayout(problem, tilewrightProblem);
            auto const&                hardware           = *device.analyticalHardware;
            // All of it, once per ranking: the launch plans read it (origami's
            // grid and reduction selection in rulePlan()), after the records
            // the engine asks for ahead of them (TilewrightLaunch::prefetch).
            prefetchLines(&hardware, sizeof(hardware));
            // A model with a device envelope (feature catalog v5) reads the
            // device as HIP and the driver's topology describe it; the others
            // read the three values above alone. The cluster bound of the
            // options (masked or shared serving) bounds every ranking.
            int const                    hipDevice = m_readsDevice ? deviceOrdinal(device) : -1;
            tilewright::DeviceDescriptor described
                = m_readsDevice ? deviceDescriptor(device, hipDevice) : tilewright::DeviceDescriptor{};
            described.wgp_per_se = boundedWgps(described.wgp_per_se);
            tilewright::Hardware const tilewrightHardware = {
                .N_CU         = hardware.N_CU,
                .lds_capacity = hardware.lds_capacity,
                .L2_capacity  = trainedL2Capacity(device, hardware),
                .device       = described,
            };
            // With the padded-pitch rule, the kernels without a cluster are
            // ranked first: every feasible kernel is scored.
            bool const unclustered = !m_clustered.empty() && paddedPitchMisaligns(tilewrightProblem);
            // The configs whose guards deny the problem stand out of the
            // ranking: ask for as many more.
            size_t const denied = guardDenied(m, n);
            size_t       depth  = numSolutions < 0 ? std::numeric_limits<size_t>::max()
                                                   : static_cast<size_t>(numSolutions);
            if(denied != 0 && depth != std::numeric_limits<size_t>::max())
                depth += denied;
            auto const context = executionContext(problem);

            static thread_local std::vector<tilewright::Result> ranked;
            std::vector<size_t>                                 positions;
            try
            {
                TilewrightLaunchScope<MyProblem> const scope(problem, device);
                if(everyScored || unclustered)
                    ranked = m_candidates.rank(tilewrightProblem,
                                               tilewrightHardware,
                                               context,
                                               unclustered ? std::numeric_limits<size_t>::max()
                                                           : depth);
                else
                    m_candidates.rank_top(
                        tilewrightProblem, tilewrightHardware, context, depth, ranked);
                if(unclustered)
                    unclusteredFirst(ranked);
                auto const& configs = m_candidates.configs();
                positions.reserve(ranked.size());
                for(auto const& r : ranked)
                {
                    if(!r.scored)
                        break;
                    size_t const position = configs[r.config_index].index;
                    if(denied != 0 && guardDenies(position, m, n))
                        continue;
                    positions.push_back(position);
                }
                if((denied != 0 || unclustered) && !everyScored && numSolutions >= 0
                   && positions.size() > static_cast<size_t>(numSolutions))
                    positions.resize(static_cast<size_t>(numSolutions));
            }
            catch(std::exception const& e)
            {
                // Ranking fails only to allocate or to plan a launch; origami
                // ranks every kernel then.
                positions.clear();
                if(diagnostics())
                    std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] ranking failed (" << e.what()
                              << "); ranking with origami instead" << std::endl;
            }
            warnNoClusterFits(tilewrightHardware.device.wgp_per_se);
            if(diagnostics())
            {
                // A note that cannot be built changes no selection.
                try
                {
                    if(!m_hardwareNoted.exchange(true))
                        std::cerr << hardwareNote(tilewrightHardware, hardware) << std::endl;
                    auto const note = positions.empty()
                                          ? unsupportedContextNote(context, tilewrightHardware)
                                          : nearestContextNote(context, tilewrightHardware);
                    if(note)
                        std::cerr << *note << std::endl;
                    if(m_readsDevice)
                    {
                        if(auto const line = unknownValuesNote(hipDevice, tilewrightHardware))
                            std::cerr << *line << std::endl;
                        if(auto const line = envelopeNote(hipDevice, context, tilewrightHardware))
                            std::cerr << *line << std::endl;
                    }
                    if(auto const line = noClusterFitsNote(tilewrightHardware.device.wgp_per_se))
                        std::cerr << *line << std::endl;
                    if(unclustered && !m_pitchNoted.exchange(true))
                        std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] arch=" << m_arch
                                  << " lda=" << tilewrightProblem.lda
                                  << " ldb=" << tilewrightProblem.ldb
                                  << ": the padding leaves a pitch less aligned than its tight "
                                     "one; kernels without a cluster ranked first"
                                  << std::endl;
                }
                catch(...)
                {
                }
            }
            return positions;
        }

        // The L2 capacity every catalog ranks with: the one the training
        // pipeline reads (HIP's l2CacheSize, as hipDescriptor() reads it),
        // not origami's L2_capacity, which follows origami's own cache model
        // and differs from HIP's on some architectures. Origami's where HIP
        // gives none.
        static size_t trainedL2Capacity(hip::HipAMDGPU const&      device,
                                        origami::hardware_t const& analytical) noexcept
        {
            return device.properties.l2CacheSize > 0
                       ? static_cast<size_t>(device.properties.l2CacheSize)
                       : analytical.L2_capacity;
        }

        // The TILEWRIGHT_DIAG line of the hardware the ranker hands the engine
        // (`given`), printed by its first ranking: the three values every
        // catalog reads, origami's L2 beside them, and the device descriptor
        // (all 0 for a model that does not read the device).
        std::string hardwareNote(tilewright::Hardware const& given,
                                 origami::hardware_t const&  analytical) const
        {
            auto const&        d = given.device;
            std::ostringstream line;
            line << "[TILEWRIGHT_DIAG TENSILELITE] arch=" << m_arch << " library=" << m_library
                 << " engine_hardware: n_cu=" << given.N_CU
                 << " lds_bytes=" << given.lds_capacity << " l2_bytes=" << given.L2_capacity
                 << " origami_l2_bytes=" << analytical.L2_capacity
                 << " reads_device=" << (m_readsDevice ? 1 : 0) << " device_cus=" << d.cus
                 << " device_xccs=" << d.xccs << " device_lds_bytes=" << d.lds_bytes
                 << " device_l2_bytes=" << d.l2_bytes
                 << " device_memory_clock_khz=" << d.memory_clock_khz
                 << " device_memory_bus_bits=" << d.memory_bus_bits
                 << " device_engine_clock_khz=" << d.engine_clock_khz
                 << " device_se_per_xcc=" << d.se_per_xcc
                 << " device_wgp_per_se=" << d.wgp_per_se
                 << " device_memory_partitions=" << d.memory_partitions
                 << " device_llc_bytes=" << d.llc_bytes;
            return line.str();
        }

        // The HIP device `device` stands for: its deviceId, else the current
        // HIP device; -1 where neither is known.
        static int deviceOrdinal(hip::HipAMDGPU const& device) noexcept
        {
            int hipDevice = device.deviceId;
            if(hipDevice < 0 && hipGetDevice(&hipDevice) != hipSuccess)
                hipDevice = -1;
            return hipDevice;
        }

        // The DeviceDescriptor of `device`, HIP device `hipDevice`
        // (deviceOrdinal()), read once per HIP device: what HIP gives
        // (hipDescriptor()), then what the driver's topology gives
        // (readTopology()); a value neither gives stays 0. HIP's values alone
        // where the topology cannot be read or kept, which only the device's
        // cluster bound reads. Notes each device it reads under TILEWRIGHT_DIAG.
        static tilewright::DeviceDescriptor deviceDescriptor(hip::HipAMDGPU const& device,
                                                             int hipDevice) noexcept
        {
            static thread_local int                          lastDevice = -2;
            static thread_local tilewright::DeviceDescriptor last;
            if(hipDevice == lastDevice)
                return last;

            tilewright::DeviceDescriptor d = hipDescriptor(device, hipDevice);
            try
            {
                static std::mutex                                            mutex;
                static std::unordered_map<int, tilewright::DeviceDescriptor> known;
                std::lock_guard<std::mutex>                                  lock(mutex);
                auto found = known.find(hipDevice);
                if(found == known.end())
                {
                    auto const& prop = device.properties;
                    readTopology(prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, d);
                    found = known.emplace(hipDevice, d).first;
                    if(diagnostics())
                        noteDevice(device, hipDevice, d);
                }
                d = found->second;
            }
            catch(...)
            {
                d = hipDescriptor(device, hipDevice);
            }
            lastDevice = hipDevice;
            last       = d;
            return d;
        }

        static tilewright::DeviceDescriptor deviceDescriptor(hip::HipAMDGPU const& device) noexcept
        {
            return deviceDescriptor(device, deviceOrdinal(device));
        }

        // What HIP gives of the descriptor of `device`, HIP device
        // `hipDevice`: the CU count TensileLite keeps (the physical one), the
        // XCCs (hipDeviceAttributeNumberOfXccs, HIP 7+), LDS per workgroup,
        // the L2 of one XCC (l2CacheSize), and the peak memory clock, memory
        // bus width and engine clock.
        static tilewright::DeviceDescriptor hipDescriptor(hip::HipAMDGPU const& device,
                                                          int hipDevice) noexcept
        {
            auto const& prop     = device.properties;
            auto const  positive = [](auto value) {
                return value > 0 ? static_cast<size_t>(value) : size_t{0};
            };
            tilewright::DeviceDescriptor d;
            d.cus              = positive(prop.multiProcessorCount);
            d.lds_bytes        = positive(prop.sharedMemPerBlock);
            d.l2_bytes         = positive(prop.l2CacheSize);
            d.memory_clock_khz = positive(prop.memoryClockRate);
            d.memory_bus_bits  = positive(prop.memoryBusWidth);
            d.engine_clock_khz = positive(prop.clockRate);
#if HIP_VERSION_MAJOR >= 7
            int xccs = 0;
            if(hipDevice >= 0
               && hipDeviceGetAttribute(&xccs, hipDeviceAttributeNumberOfXccs, hipDevice)
                      == hipSuccess)
                d.xccs = positive(xccs);
#else
            (void)hipDevice;
#endif
            return d;
        }

        // The TILEWRIGHT_DIAG line of `d`, the descriptor of `device`, HIP
        // device `hipDevice`.
        static void noteDevice(hip::HipAMDGPU const&               device,
                               int                                 hipDevice,
                               tilewright::DeviceDescriptor const& d) noexcept
        {
            try
            {
                std::cerr << "[TILEWRIGHT_DIAG TENSILELITE] device=" << hipDevice
                          << " arch=" << device.archName() << " cus=" << d.cus
                          << " xccs=" << d.xccs << " lds_bytes=" << d.lds_bytes
                          << " l2_bytes=" << d.l2_bytes
                          << " memory_clock_khz=" << d.memory_clock_khz
                          << " memory_bus_bits=" << d.memory_bus_bits
                          << " engine_clock_khz=" << d.engine_clock_khz
                          << " se_per_xcc=" << d.se_per_xcc << " wgp_per_se=" << d.wgp_per_se
                          << " memory_partitions=" << d.memory_partitions
                          << " llc_bytes=" << d.llc_bytes << std::endl;
            }
            catch(...)
            {
            }
        }

        // Into `d`, what the driver's topology gives of the GPU at PCI
        // `domain`:`bus`:`deviceNumber` (Linux sysfs, under
        // TILEWRIGHT_SYSFS_ROOT in place of /sys when it is set, as the
        // training pipeline reads it; nothing elsewhere): from its KFD node,
        // the shader engines per XCC (array_count over simd_arrays_per_engine,
        // over num_xcc), wgp_per_se (counted from the node's CUs and shader
        // engines: the CUs over the shader engines; their mean, rounded down,
        // where they differ) and the last-level cache (every cache above level
        // 2, in total); from the card, its memory partitions (NPS<n>). A
        // topology that cannot be read leaves these values 0.
        static void readTopology(int                           domain,
                                 int                           bus,
                                 int                           deviceNumber,
                                 tilewright::DeviceDescriptor& d) noexcept
        {
#if defined(__linux__)
            try
            {
                namespace fs           = std::filesystem;
                char const*    rootVar = std::getenv("TILEWRIGHT_SYSFS_ROOT");
                fs::path const root
                    = rootVar != nullptr && rootVar[0] != '\0' ? fs::path(rootVar) : fs::path("/sys");
                auto const props = [](fs::path const& file) {
                    std::unordered_map<std::string, std::uint64_t> values;
                    std::ifstream                                  in(file);
                    std::string                                    name;
                    std::uint64_t                                  value = 0;
                    while(in >> name >> value)
                        values[name] = value;
                    return values;
                };
                std::uint64_t const location = (static_cast<std::uint64_t>(bus) << 8)
                                               | (static_cast<std::uint64_t>(deviceNumber) << 3);
                std::error_code ec;
                for(fs::directory_iterator it(root / "class/kfd/kfd/topology/nodes", ec), end;
                    !ec && it != end;
                    it.increment(ec))
                {
                    auto p = props(it->path() / "properties");
                    if(p["simd_count"] == 0 || p["location_id"] != location
                       || p["domain"] != static_cast<std::uint64_t>(domain))
                        continue;
                    std::uint64_t const xccs   = std::max<std::uint64_t>(p["num_xcc"], 1);
                    std::uint64_t const arrays = p["array_count"];
                    std::uint64_t const perSe  = p["simd_arrays_per_engine"];
                    std::uint64_t const ses = perSe != 0 && arrays % perSe == 0 ? arrays / perSe : 0;
                    std::uint64_t const cus
                        = p["simd_per_cu"] != 0 ? p["simd_count"] / p["simd_per_cu"] : 0;
                    if(ses != 0 && ses % xccs == 0)
                        d.se_per_xcc = static_cast<size_t>(ses / xccs);
                    if(ses != 0 && cus >= ses)
                        d.wgp_per_se = static_cast<size_t>(cus / ses);
                    std::uint64_t   llc = 0;
                    std::error_code cacheEc;
                    for(fs::directory_iterator cache(it->path() / "caches", cacheEc), cacheEnd;
                        !cacheEc && cache != cacheEnd;
                        cache.increment(cacheEc))
                    {
                        auto c = props(cache->path() / "properties");
                        if(c["level"] > 2)
                            llc += c["size"] * 1024;
                    }
                    d.llc_bytes = static_cast<size_t>(llc);
                    break;
                }
                char pci[32];
                std::snprintf(pci, sizeof pci, "%04x:%02x:%02x.0", domain, bus, deviceNumber);
                std::ifstream mode(root / "bus/pci/devices" / pci / "current_memory_partition");
                std::string   nps;
                if(mode >> nps && nps.size() > 3 && nps.compare(0, 3, "NPS") == 0)
                {
                    long const n = std::strtol(nps.c_str() + 3, nullptr, 10);
                    if(n > 0)
                        d.memory_partitions = static_cast<size_t>(n);
                }
            }
            catch(...)
            {
                d.se_per_xcc        = 0;
                d.wgp_per_se        = 0;
                d.memory_partitions = 0;
                d.llc_bytes         = 0;
            }
#else
            (void)domain;
            (void)bus;
            (void)deviceNumber;
            (void)d;
#endif
        }

        // The leading dimensions and batch strides of `problem`, in elements,
        // into `p`, for a problem with one free index of each operand, one
        // bound index and at most one batch index; the others leave them 0
        // (tight). A batch stride is read only for a batch of more than one.
        template <typename MyProblem>
        static void setLayout(MyProblem const& problem, tilewright::Problem& p)
        {
            if(problem.freeIndicesA().size() != 1 || problem.freeIndicesB().size() != 1
               || problem.boundIndices().size() != 1 || problem.batchIndices().size() > 1)
                return;
            auto const& freeA = problem.freeIndicesA()[0];
            auto const& freeB = problem.freeIndicesB()[0];
            auto const& bound = problem.boundIndices()[0];
            p.lda             = pitch(problem.a(), freeA.i, bound.a);
            p.ldb             = pitch(problem.b(), freeB.i, bound.b);
            p.ldc             = pitch(problem.c(), freeA.c, freeB.c);
            p.ldd             = pitch(problem.d(), freeA.d, freeB.d);
            if(problem.batchIndices().size() == 1 && p.batch > 1)
            {
                auto const& batch = problem.batchIndices()[0];
                p.stride_a        = strideOf(problem.a(), batch.a);
                p.stride_b        = strideOf(problem.b(), batch.b);
                p.stride_c        = strideOf(problem.c(), batch.c);
                p.stride_d        = strideOf(problem.d(), batch.d);
            }
        }

        // The stride of whichever of dimensions `x` and `y` of `tensor` is not
        // the contiguous one; 0 when neither is contiguous.
        static size_t pitch(TensorDescriptor const& tensor, size_t x, size_t y)
        {
            auto const& strides = tensor.strides();
            if(x >= strides.size() || y >= strides.size())
                return 0;
            if(strides[x] == 1)
                return strides[y];
            if(strides[y] == 1)
                return strides[x];
            return 0;
        }

        static size_t strideOf(TensorDescriptor const& tensor, size_t dimension)
        {
            auto const& strides = tensor.strides();
            return dimension < strides.size() ? strides[dimension] : 0;
        }

        // Whether the padding of `p` leaves the pitch of A or B less aligned
        // than its tight one (the contiguous dimension's), and the less
        // aligned of the two pitches below 16 bytes, as feature catalog v4's
        // row alignment counts it: the case where a model of that catalog,
        // which reads the row alignment of the tight pitch, overrates
        // clustered kernels.
        static bool paddedPitchMisaligns(tilewright::Problem const& p)
        {
            size_t const tightA = p.a_transpose == tilewright::Transpose::T ? p.size.k : p.size.m;
            size_t const tightB = p.b_transpose == tilewright::Transpose::T ? p.size.n : p.size.k;
            size_t const a      = rowAlignBytes(p.lda != 0 ? p.lda : tightA, p.a_dtype);
            size_t const b      = rowAlignBytes(p.ldb != 0 ? p.ldb : tightB, p.b_dtype);
            return (a < rowAlignBytes(tightA, p.a_dtype) || b < rowAlignBytes(tightB, p.b_dtype))
                   && std::min(a, b) < 16;
        }

        // The largest power of two, in bytes, that divides a row of `lead`
        // elements of `type`, at most 256; 0 for a row of less than a byte's
        // alignment, and 256 for an empty one.
        static size_t rowAlignBytes(size_t lead, tilewright::DataType type)
        {
            size_t const bits = lead * elementBits(type);
            if(bits == 0)
                return 256;
            return std::min<size_t>(bits & (~bits + 1), 256 * 8) / 8;
        }

        // Bits of one element of `type`, as the feature catalogs count them
        // (16 for a type they do not know).
        static size_t elementBits(tilewright::DataType type)
        {
            switch(type)
            {
            case tilewright::DataType::Float:
            case tilewright::DataType::XFloat32:
            case tilewright::DataType::Int32:
                return 32;
            case tilewright::DataType::Double:
                return 64;
            case tilewright::DataType::Float8:
            case tilewright::DataType::Float8_fnuz:
            case tilewright::DataType::BFloat8:
            case tilewright::DataType::BFloat8_fnuz:
            case tilewright::DataType::Int8:
            case tilewright::DataType::Float8BFloat8:
            case tilewright::DataType::BFloat8Float8:
            case tilewright::DataType::Float8BFloat8_fnuz:
            case tilewright::DataType::BFloat8Float8_fnuz:
                return 8;
            case tilewright::DataType::Float6:
            case tilewright::DataType::BFloat6:
                return 6;
            case tilewright::DataType::Float4:
            case tilewright::DataType::Int4:
                return 4;
            default:
                return 16;
            }
        }

        // `ranked` with its scored results reordered, stably, so that the
        // configs without a cluster come first.
        void unclusteredFirst(std::vector<tilewright::Result>& ranked) const
        {
            auto const scoredEnd = std::find_if(ranked.begin(), ranked.end(), [](auto const& r) {
                return !r.scored;
            });
            std::stable_partition(ranked.begin(), scoredEnd, [&](auto const& r) {
                return !m_clustered[r.config_index];
            });
        }

        // The cluster bound `own` (0: unknown), at most the options' bound.
        size_t boundedWgps(size_t own) const noexcept
        {
            if(m_wgpsPerSe == 0)
                return own;
            return own != 0 ? std::min(own, m_wgpsPerSe) : m_wgpsPerSe;
        }

        // The TILEWRIGHT_DIAG line for a device whose descriptor leaves values
        // unknown (0), the first time the ranker ranks for HIP device
        // `hipDevice` (deviceOrdinal()): each such value and the one the model
        // reads in its place, its training device's (unknown CUs: the device's
        // N_CU first); nullopt otherwise.
        std::optional<std::string> unknownValuesNote(int                         hipDevice,
                                                     tilewright::Hardware const& hardware) const
        {
            auto const& d = hardware.device;
            auto const& t = m_trainingDevice;
            std::pair<char const*, std::array<size_t, 2>> const fields[]
                = {{"cus", {d.cus, hardware.N_CU != 0 ? hardware.N_CU : t.cus}},
                   {"xccs", {d.xccs, t.xccs}},
                   {"lds_bytes", {d.lds_bytes, t.lds_bytes}},
                   {"l2_bytes", {d.l2_bytes, t.l2_bytes}},
                   {"memory_clock_khz", {d.memory_clock_khz, t.memory_clock_khz}},
                   {"memory_bus_bits", {d.memory_bus_bits, t.memory_bus_bits}},
                   {"engine_clock_khz", {d.engine_clock_khz, t.engine_clock_khz}}};
            if(std::none_of(std::begin(fields), std::end(fields), [](auto const& field) {
                   return field.second[0] == 0;
               }))
                return std::nullopt;
            // The device this thread last checked for this ranker.
            static thread_local std::pair<std::uint64_t, int> last{0, -2};
            if(last.first == m_id && last.second == hipDevice)
                return std::nullopt;
            {
                std::lock_guard<std::mutex> lock(m_reportedMutex);
                last = {m_id, hipDevice};
                if(m_unknownReported.find(hipDevice) != m_unknownReported.end())
                    return std::nullopt;
                m_unknownReported.insert(hipDevice);
            }
            std::ostringstream line;
            line << "[TILEWRIGHT_DIAG TENSILELITE] arch=" << m_arch << " device=" << hipDevice
                 << ": device values unknown, ranked with the model's training device's:";
            for(auto const& [name, values] : fields)
            {
                if(values[0] == 0)
                    line << " " << name << "=" << values[1];
            }
            return line.str();
        }

        // The TILEWRIGHT_DIAG line for a device outside the model's device
        // envelope, the first time the ranker meets that context: each axis
        // of the envelope with the device's value and, for one outside its
        // trained range, the range and the value the ranking reads; nullopt
        // otherwise. The check runs once per HIP device `hipDevice` and
        // context, which fix what it reads (the device's descriptor and the
        // options' bound), for at most MaxEnvelopeChecks of them.
        std::optional<std::string> envelopeNote(int                                 hipDevice,
                                                tilewright::ExecutionContext const& context,
                                                tilewright::Hardware const&         hardware) const
        {
            EnvelopeCheck const key{hipDevice,
                                    context.cu_budget,
                                    static_cast<int>(context.schedule),
                                    context.uniform_summation_order};
            // The device and context this thread last checked for this ranker.
            static thread_local std::pair<std::uint64_t, EnvelopeCheck> last{0, {}};
            if(last.first == m_id && last.second == key)
                return std::nullopt;
            {
                std::lock_guard<std::mutex> lock(m_reportedMutex);
                last = {m_id, key};
                if(m_envelopeChecked.size() >= MaxEnvelopeChecks
                   || m_envelopeChecked.find(key) != m_envelopeChecked.end())
                    return std::nullopt;
                m_envelopeChecked.insert(key);
            }
            auto const values
                = tilewright::device_envelope_check(m_candidates.model(), hardware, context);
            if(std::none_of(values.begin(), values.end(), [](auto const& v) { return v.outside; }))
                return std::nullopt;
            std::tuple<size_t, int, bool> const reported{context.cu_budget,
                                                         static_cast<int>(context.schedule),
                                                         context.uniform_summation_order};
            std::lock_guard<std::mutex> lock(m_reportedMutex);
            if(m_envelopeReported.find(reported) != m_envelopeReported.end())
                return std::nullopt;
            m_envelopeReported.insert(reported);
            std::ostringstream line;
            line << "[TILEWRIGHT_DIAG TENSILELITE] arch=" << m_arch
                 << " cu_budget=" << context.cu_budget
                 << " device outside the trained envelope:";
            for(auto const& v : values)
            {
                line << " " << tilewright::device_axis_name(v.axis) << "=" << v.value;
                if(v.outside)
                {
                    line << " (trained " << v.lo << " to " << v.hi;
                    if(v.served != v.value)
                        line << ", ranked at " << v.served;
                    line << ")";
                }
            }
            line << "; ranked by tilewright as the nearest trained device";
            return line.str();
        }

        // The TILEWRIGHT_DIAG line for a context the model scores nothing in
        // (a schedule or a uniform summation order it does not list), the
        // first time the ranker meets that context; nullopt otherwise.
        std::optional<std::string>
            unsupportedContextNote(tilewright::ExecutionContext const& context,
                                   tilewright::Hardware const&         hardware) const
        {
            if(tilewright::scoring_context(m_candidates.model(), context, hardware))
                return std::nullopt;
            std::lock_guard<std::mutex> lock(m_reportedMutex);
            if(!m_reported
                    .emplace(context.cu_budget,
                             static_cast<int>(context.schedule),
                             context.uniform_summation_order)
                    .second)
                return std::nullopt;
            auto const   info  = tilewright::describe(m_candidates.model());
            size_t const floor = info.min_effective_cus;
            return "[TILEWRIGHT_DIAG TENSILELITE] arch=" + m_arch
                   + " cu_budget=" + std::to_string(context.cu_budget)
                   + " schedule=" + std::to_string(static_cast<int>(context.schedule))
                   + summationOrderField(context, info) + " n_cu=" + std::to_string(hardware.N_CU)
                   + (floor != 0 ? " min_effective_cus=" + std::to_string(floor) : std::string())
                   + ": the model does not support this context; ranking with origami";
        }

        // " uniform_summation_order=<0|1>" for a call with uniform summation
        // order or a model that declares the orders it serves, else nothing.
        static std::string summationOrderField(tilewright::ExecutionContext const& context,
                                               tilewright::ModelInfo const&        info)
        {
            if(!context.uniform_summation_order && info.uso_modes == 0x3)
                return {};
            return std::string(" uniform_summation_order=")
                   + (context.uniform_summation_order ? "1" : "0");
        }

        // The TILEWRIGHT_DIAG line for a context outside the model's range
        // only by its CU budget, which it ranks at the nearest budget in it
        // (tilewright::scoring_context), the first time the ranker meets that
        // context; nullopt otherwise.
        std::optional<std::string> nearestContextNote(tilewright::ExecutionContext const& context,
                                                      tilewright::Hardware const& hardware) const
        {
            auto const& model = m_candidates.model();
            if(tilewright::supports(model, context, hardware))
                return std::nullopt;
            auto const at = tilewright::scoring_context(model, context, hardware);
            if(!at)
                return std::nullopt;
            std::lock_guard<std::mutex> lock(m_reportedMutex);
            if(!m_reported
                    .emplace(context.cu_budget,
                             static_cast<int>(context.schedule),
                             context.uniform_summation_order)
                    .second)
                return std::nullopt;
            auto const   info  = tilewright::describe(model);
            size_t const floor = info.min_effective_cus;
            return "[TILEWRIGHT_DIAG TENSILELITE] arch=" + m_arch
                   + " cu_budget=" + std::to_string(context.cu_budget)
                   + " schedule=" + std::to_string(static_cast<int>(context.schedule))
                   + summationOrderField(context, info) + " n_cu=" + std::to_string(hardware.N_CU)
                   + (floor != 0 ? " min_effective_cus=" + std::to_string(floor) : std::string())
                   + ": outside the model's CU range; ranked as cu_budget="
                   + std::to_string(at->cu_budget)
                   + ", the kernels launch with cu_budget=" + std::to_string(context.cu_budget);
        }

        // The TILEWRIGHT_DIAG line for a cluster bound of `wgpsPerSe`
        // workgroups (clusterBound()) that no cluster of the pool fits, so
        // that the library offers no kernel, the first time the ranker meets
        // that bound; nullopt otherwise.
        std::optional<std::string> noClusterFitsNote(size_t wgpsPerSe) const
        {
            if(wgpsPerSe == 0 || m_smallestCluster <= wgpsPerSe)
                return std::nullopt;
            std::lock_guard<std::mutex> lock(m_reportedMutex);
            if(m_noFitReported.find(wgpsPerSe) != m_noFitReported.end())
                return std::nullopt;
            m_noFitReported.insert(wgpsPerSe);
            return "[TILEWRIGHT_DIAG TENSILELITE] arch=" + m_arch + " library=" + m_library
                   + " wgp_per_se=" + std::to_string(wgpsPerSe)
                   + ": the cluster fit leaves no kernel (the smallest cluster holds "
                   + std::to_string(m_smallestCluster) + " workgroups); the library offers none";
        }

        // Warns once per process, whatever TILEWRIGHT_DIAG says, when the
        // cluster bound `wgpsPerSe` leaves the library no kernel.
        void warnNoClusterFits(size_t wgpsPerSe) const noexcept
        {
            if(wgpsPerSe == 0 || m_smallestCluster <= wgpsPerSe)
                return;
            static std::atomic<bool> warned{false};
            if(warned.exchange(true))
                return;
            try
            {
                std::cerr << "hipBLASLt Warning: the kernels tilewright ranks for " << m_library
                          << " launch clusters of at least " << m_smallestCluster
                          << " workgroups, more than this process's cluster bound of " << wgpsPerSe
                          << ", so the library offers no kernel. HSA_CU_MASK without "
                             "TENSILE_TILEWRIGHT_WGPS_PER_SE sets the bound to 1; "
                             "TENSILE_TILEWRIGHT_WGPS_PER_SE=<n> sets it to the largest cluster, in "
                             "workgroups, the kernels can place.\n";
            }
            catch(...)
            {
            }
        }

        // The architecture of the library's kernels.
        std::string const& arch() const noexcept
        {
            return m_arch;
        }

        // The id of the launch model the ranker plans with; empty without one.
        std::string const& launchModel() const noexcept
        {
            return m_launchModel;
        }

        tilewright::CandidateSet const& candidates() const noexcept
        {
            return m_candidates;
        }

        // The blocklist the ranker's pool was built with; null without one.
        Blocklist const& blocklist() const noexcept
        {
            return m_blocklist;
        }

        // Whether the blocklist left pool position `position` out of the pool.
        bool blocked(size_t position) const noexcept
        {
            return position < m_blocked.size() && m_blocked[position];
        }

        bool blocksAny() const noexcept
        {
            return !m_blocked.empty();
        }

        // The guards the ranker's pool was built with; null without them (a
        // model trained without kernel guards).
        Guards const& guards() const noexcept
        {
            return m_guards;
        }

        // Whether the guards of pool position `position` deny a problem whose
        // free sizes are `m` (of A) and `n` (of B).
        bool guardDenies(size_t position, size_t m, size_t n) const noexcept
        {
            if(position >= m_guarded.size())
                return false;
            auto const& bounds = m_guarded[position];
            return m < bounds[0] || n < bounds[1];
        }

        // How many of the pool's kernels their guards deny for free sizes `m`
        // and `n`.
        size_t guardDenied(size_t m, size_t n) const noexcept
        {
            size_t denied = 0;
            for(size_t const position : m_guardedPositions)
                denied += guardDenies(position, m, n) ? 1 : 0;
            return denied;
        }

        bool guardsAny() const noexcept
        {
            return !m_guardedPositions.empty();
        }

        // The cluster bound, in workgroups, of a ranking on `device` (0: every
        // cluster): the device's own for a model that reads the device
        // descriptor, at most the options' bound.
        size_t clusterBound(hip::HipAMDGPU const& device) const
        {
            return boundedWgps(m_readsDevice ? deviceDescriptor(device).wgp_per_se : 0);
        }

        // The blocklist names that match no kernel of the pool, sorted.
        std::vector<std::string> const& unresolvedBlocklistNames() const noexcept
        {
            return m_unresolved;
        }

        // The library the ranker ranks, as warnings name it.
        std::string const& library() const noexcept
        {
            return m_library;
        }

        // Warns when some blocklist names match no kernel of the pool: they
        // leave nothing out, so a kernel one was written for is offered when
        // its name differs in more than the tokens blocklistKey() drops.
        void warnUnresolvedBlocklistNames() const
        {
            if(m_unresolved.empty())
                return;
            std::cerr << "hipBLASLt Warning: " << m_unresolved.size() << " of the "
                      << m_blocklist->size() << " names in the tilewright blocklist of "
                      << m_library << " match no kernel tilewright ranks for it, even without";
            char const* separator = " their ";
            for(std::string_view const token : BlocklistIgnoredTokens)
            {
                std::cerr << separator << token;
                separator = "/";
            }
            std::cerr << " tokens (the first: " << m_unresolved.front()
                      << "); they leave nothing out.\n";
        }

        static constexpr char const* BlocklistSuffix = ".tilewright.blocklist";
        static constexpr char const* GuardsSuffix    = ".tilewright.guards";
        static constexpr char const* PriorSuffix     = ".tilewright.prior";
        static constexpr char const* VetoSuffix      = ".tilewright.veto";

        // The name tokens, an abbreviated parameter and its value, that builds
        // of TensileLite spell differently for one kernel: IA (InterleaveAlpha),
        // which older builds leave out of names, and PKA (PreloadKernArgs),
        // which a build turns off when its compiler cannot preload kernel
        // arguments. The training pipeline's blocklist reader drops the same
        // tokens.
        static constexpr std::array<std::string_view, 2> BlocklistIgnoredTokens{"IA", "PKA"};

        // `name` without its BlocklistIgnoredTokens: every '_'-separated part
        // that is one of them followed by its value (decimal digits, after an
        // 'n' when negative) is dropped with its separator. A blocklist name
        // names every kernel whose name has its key.
        static std::string blocklistKey(std::string_view name)
        {
            std::string key;
            key.reserve(name.size());
            bool first = true;
            for(size_t start = 0;;)
            {
                size_t const           end  = std::min(name.find('_', start), name.size());
                std::string_view const part = name.substr(start, end - start);
                if(!ignoredToken(part))
                {
                    if(!first)
                        key += '_';
                    key += part;
                    first = false;
                }
                if(end == name.size())
                    return key;
                start = end + 1;
            }
        }

    private:
        // A device and context envelopeNote() checked: the HIP device, the CU
        // budget, the schedule and the uniform summation order.
        using EnvelopeCheck = std::tuple<int, size_t, int, bool>;

        // The devices and contexts a ranker checks against its envelope.
        static constexpr size_t MaxEnvelopeChecks = 1024;

        // Distinct for every ranker of the process.
        static std::uint64_t nextRankerId() noexcept
        {
            static std::atomic<std::uint64_t> count{0};
            return ++count;
        }

        // Whether `part` is a BlocklistIgnoredTokens token with its value.
        static bool ignoredToken(std::string_view part)
        {
            for(std::string_view const token : BlocklistIgnoredTokens)
            {
                if(part.substr(0, token.size()) != token)
                    continue;
                std::string_view value = part.substr(token.size());
                if(!value.empty() && value.front() == 'n')
                    value.remove_prefix(1);
                if(!value.empty() && std::all_of(value.begin(), value.end(), [](char c) {
                       return c >= '0' && c <= '9';
                   }))
                    return true;
            }
            return false;
        }

        // TILEWRIGHT_DIAG, read as tilewright reads it.
        static bool diagnostics()
        {
            static bool const on = [] {
                char const* value = std::getenv("TILEWRIGHT_DIAG");
                return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
            }();
            return on;
        }

        // The architecture a library file holds kernels for: the compiler
        // target of the last '_' part of its stem, without a stepping
        // ("-strict"), as the training pipeline's launch_arch() names it, so
        // every library one model ships for names the same launch model.
        static std::string logicArch(std::string const& logicFile)
        {
            std::string const stem = logicStem(logicFile);
            size_t const      pos  = stem.rfind('_');
            if(pos == std::string::npos)
                return {};
            std::string arch = stem.substr(pos + 1);
            arch             = arch.substr(0, arch.find(':'));
            if(arch.rfind("gfx", 0) == 0)
                arch = arch.substr(0, arch.find('-'));
            return arch;
        }

        // Logic stems contain no '.', and the file may carry two extensions.
        static std::string logicStem(std::string const& logicFile, std::string* dir = nullptr)
        {
            std::string stem         = logicFile;
            size_t      directoryPos = stem.rfind('/');
#ifdef _WIN32
            if(directoryPos == std::string::npos)
                directoryPos = stem.rfind('\\');
#endif
            if(directoryPos != std::string::npos)
            {
                if(dir != nullptr)
                    *dir = stem.substr(0, directoryPos);
                stem = stem.substr(directoryPos + 1);
            }
            return stem.substr(0, stem.find('.'));
        }

        static void warnUnusable(std::string const& stem, std::string const& error)
        {
            std::cerr << "hipBLASLt Warning: TENSILE_USE_TILEWRIGHT is set but the tilewright "
                         "model for "
                      << stem << " could not be used (" << error
                      << "); ranking with origami instead.\n";
        }

        // Default exactly when ExactLogicLibrary::findTopSolutions computes
        // effectiveDynamic as false.
        template <typename MyProblem>
        static tilewright::Schedule schedule(MyProblem const& problem)
        {
            switch(Debug::Instance().streamK5ForceMode())
            {
            case 0:
                return tilewright::Schedule::Default;
            case 1:
                return tilewright::Schedule::Dynamic;
            default:
                break;
            }
            switch(problem.getParams().streamKTileSchedulingMode())
            {
            case 0:
                return tilewright::Schedule::Default;
            case 2:
                return tilewright::Schedule::Auto;
            default:
                return tilewright::Schedule::Dynamic;
            }
        }

        // The training pipeline derives the same names and values from the
        // sizeMapping keys of the library .dat; both sides change together.
        // The cluster dimensions are there for every model: every ranking
        // bounds the clusters it ranks (tilewright::DeviceDescriptor::wgp_per_se).
        static std::vector<tilewright::Attribute>
            makeAttributes(SizeMapping const& s, std::vector<std::string> const* names)
        {
            std::vector<tilewright::Attribute> attributes;
            auto const read = [names](char const* name) {
                return names == nullptr || std::strncmp(name, "cluster_dim_", 12) == 0
                       || std::find(names->begin(), names->end(), name) != names->end();
            };
            auto add = [&attributes, &read](char const* name, auto value) {
                if(read(name))
                    attributes.push_back({name, static_cast<std::int64_t>(value)});
            };
            add("wave_num", s.waveNum);
            add("work_group_x", s.workGroupSize.x);
            add("work_group_y", s.workGroupSize.y);
            add("work_group_z", s.workGroupSize.z);
            add("thread_tile_x", s.threadTile.x);
            add("thread_tile_y", s.threadTile.y);
            add("thread_tile_z", s.threadTile.z);
            add("gwvw_c", s.gwvwC);
            add("stagger_u", s.staggerU);
            add("stagger_u_mapping", s.staggerUMapping);
            add("global_split_u_pgr", s.globalSplitUPGR);
            add("global_split_u", s.globalSplitU);
            add("stagger_stride_shift", s.staggerStrideShift);
            add("workgroup_mapping", s.workGroupMapping);
            add("workgroup_mapping_xcc", s.workGroupMappingXCC);
            add("workgroup_mapping_xcc_group", s.workGroupMappingXCCGroup);
            add("global_split_u_coalesced", s.globalSplitUCoalesced);
            add("global_split_u_wgm_round_robin", s.globalSplitUWorkGroupMappingRoundRobin);
            add("pack_batch_dims", s.packBatchDims);
            add("pack_summation_dims", s.packSummationDims);
            add("magic_div_alg", s.magicDivAlg);
            add("stream_k_atomic", s.streamKAtomic);
            add("tile_processing_strategy", tilewrightAttributeValue(s.tileProcessingStrategy));
            add("work_assignment", tilewrightAttributeValue(s.workAssignment));
            add("prefetch_across_persistent", s.prefetchAcrossPersistent);
            add("persistent_kernel", s.persistentKernel);
            add("persistent_kernel_along_batch", s.persistentKernelAlongBatch);
            add("source_kernel", s.sourceKernel);
            add("global_accumulation", s.globalAccumulation);
            add("adaptive_gemm_gsua", s.adaptiveGemmGSUA);
            add("activation_fused", s.activationFused);
            add("prefetch_global_read", s.PrefetchGlobalRead);
            add("math_clocks_unrolled_loop", s.MathClocksUnrolledLoop);
            add("non_temporal_a", s.nonTemporalA);
            add("non_temporal_b", s.nonTemporalB);
            add("temporal_hint_a", s.temporalHintA);
            add("temporal_hint_b", s.temporalHintB);
            add("temporal_hint_d", s.temporalHintD);
            add("has_temporal_hint", s.hasTemporalHint);
            add("adaptive_gemm_ntab", s.adaptiveGemmNTAB);
            add("custom_main_loop_scheduling", s.customMainLoopScheduling);
            add("use_subtile_impl", s.useSubtileImpl);
            add("source_swap", s.SourceSwap);
            add("non_temporal_d", s.NonTemporalD);
            add("wave_separate_global_read_a", s.WaveSeparateGlobalReadA);
            add("wave_separate_global_read_b", s.WaveSeparateGlobalReadB);
            add("unroll_loop_swap_global_read_order", s.UnrollLoopSwapGlobalReadOrder);
            add("direct_to_vgpr_a", s.DirectToVgprA);
            add("direct_to_vgpr_b", s.DirectToVgprB);
            add("num_loads_coalesced_a", s.NumLoadsCoalescedA);
            add("num_loads_coalesced_b", s.NumLoadsCoalescedB);
            add("wave_group_0", s.waveGroup[0]);
            add("wave_group_1", s.waveGroup[1]);
            add("vector_width_a", s.VectorWidthA);
            add("vector_width_b", s.VectorWidthB);
            add("local_split_u", s.LocalSplitU);
            add("direct_to_lds_a", s.DirectToLdsA);
            add("direct_to_lds_b", s.DirectToLdsB);
            add("expert_scheduling_mode", s.expertSchedulingMode);
            add("cluster_dim_x", s.clusterDim.x);
            add("cluster_dim_y", s.clusterDim.y);
            add("cluster_dim_z", s.clusterDim.z);
            return attributes;
        }

        tilewright::CandidateSet                 m_candidates;
        std::string                              m_arch;
        Blocklist                                m_blocklist;
        std::vector<bool>                        m_blocked;
        std::vector<std::string>                 m_unresolved;
        std::string                              m_library;
        std::string                              m_launchModel;
        Guards                                   m_guards;
        std::vector<GuardBounds>                 m_guarded;
        std::vector<size_t>                      m_guardedPositions;
        mutable std::mutex                       m_reportedMutex;
        mutable std::set<std::tuple<size_t, int, bool>> m_reported;
        // Whether the model reads the device descriptor (it has a device
        // envelope), its training device, the HIP devices unknownValuesNote()
        // and the contexts envelopeNote() reported, the devices and contexts
        // envelopeNote() checked (once each: they give the same values every
        // time), the configs whose kernel launches clusters (empty: no
        // padded-pitch rule), and whether the rule's line and the hardware
        // line were printed.
        bool                                            m_readsDevice = false;
        tilewright::DeviceDescriptor                    m_trainingDevice;
        // The cluster bound, in workgroups, the options give every ranking
        // (0: the device's own, for a model that reads the device
        // descriptor), the workgroups of the pool's smallest cluster (0: an
        // empty pool), and the bounds noClusterFitsNote() reported.
        size_t                                          m_wgpsPerSe       = 0;
        size_t                                          m_smallestCluster = 0;
        mutable std::set<size_t>                        m_noFitReported;
        mutable std::set<int>                           m_unknownReported;
        mutable std::set<std::tuple<size_t, int, bool>> m_envelopeReported;
        mutable std::set<EnvelopeCheck>                 m_envelopeChecked;
        std::vector<bool>                               m_clustered;
        mutable std::atomic<bool>                       m_pitchNoted{false};
        mutable std::atomic<bool>                       m_hardwareNoted{false};
        // The notes' thread-local fast paths tell rankers apart by it.
        std::uint64_t const m_id = nextRankerId();
    };

    /**
     * The pools a library ranks when tilewright also ranks its problem type's
     * Equality kernels (the bank): one per device, because a device runs only
     * the bank kernels whose hardware predicate accepts it.
     *
     * Pool position i < P (P kernels in the library's own pool) is the library's
     * kernel i; position P + j is bank[j]. The bank holds, in ascending solution
     * index, the Equality-row solutions whose hardware predicate accepts the
     * device, of every library file that holds the same problem type for the
     * same architecture (libraryProblemTypeKey; the library's own file
     * included), less the solutions of the library's own pool. The training
     * pipeline builds the same pool for its benchmark device.
     */
    template <typename MySolution>
    class TilewrightBank
    {
    public:
        struct Pool
        {
            std::vector<std::shared_ptr<MySolution>> bank;
            // Null when the bank is empty or could not be ranked: the library's
            // own ranker ranks its own pool then.
            std::shared_ptr<const TilewrightRanker> ranker;
        };

        explicit TilewrightBank(tilewright::ModelPtr model)
            : m_model(std::move(model))
        {
        }

        tilewright::ModelPtr const& model() const noexcept
        {
            return m_model;
        }

        // The pool of `device`, made by build() the first time the device asks.
        template <typename Build>
        Pool const& pool(AMDGPU const& device, Build&& build) const
        {
            Device const key{device.processor, device.computeUnitCount, device.pciChipId()};
            if(Entry const* last = m_last.load(std::memory_order_acquire);
               last && last->device == key)
                return last->pool;

            std::lock_guard<std::mutex> lock(m_mutex);
            for(auto const& entry : m_entries)
            {
                if(entry.device == key)
                {
                    m_last.store(&entry, std::memory_order_release);
                    return entry.pool;
                }
            }
            m_entries.push_back(Entry{key, build()});
            m_last.store(&m_entries.back(), std::memory_order_release);
            return m_entries.back().pool;
        }

    private:
        // The fields AMDGPU::operator== compares.
        struct Device
        {
            AMDGPU::Processor  processor;
            int                computeUnitCount;
            std::optional<int> pciChipId;

            bool operator==(Device const& other) const
            {
                return processor == other.processor && computeUnitCount == other.computeUnitCount
                       && pciChipId == other.pciChipId;
            }
        };

        struct Entry
        {
            Device device;
            Pool   pool;
        };

        tilewright::ModelPtr              m_model;
        mutable std::mutex                m_mutex;
        mutable std::list<Entry>          m_entries;
        mutable std::atomic<Entry const*> m_last{nullptr};
    };
} // namespace TensileLite
