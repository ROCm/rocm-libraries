/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Tensile/Debug.hpp>
#include <Tensile/ExternalSolutionResolver.hpp>
#include <Tensile/ReadMostlyMap.hpp>
#include <Tensile/SingleSolutionLibrary.hpp>
#include <Tensile/SolutionBlobCache.hpp>
#include <Tensile/SolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/TensorOps.hpp>
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
#include <Tensile/LocalKernelIndex.hpp>
#include <Tensile/LocalKernelLibrary.hpp>
#endif

#include <tensilelitehost/export.h>

namespace fs = std::filesystem;

namespace TensileLite
{

    /**
 * \ingroup SolutionLibrary
 */
    template <typename MySolution>
    using SolutionMap = std::map<int, std::shared_ptr<MySolution>>;

    template <typename MySolution>
    struct LibraryIOContext
    {
        std::string                  filename;
        std::vector<LazyLoadingInit> preloaded;
        // If lazy loading is used, this may be updated in const functions
        SolutionMap<MySolution>* solutions;
        std::mutex*              solutionsGuard;
        std::set<std::string>*   loadedFiles;

        void* indexLoadedLibraries;

        // Set only when loading an indexed (format_version 2) file. Leaf nodes
        // capture this instead of resolving an index against `solutions`, which
        // stays empty for indexed files.
        std::shared_ptr<SolutionBlobCache<MySolution>> blobCache;

        // Points at the owning master's shard caches, keyed by file prefix, so a
        // placeholder can publish a shard's indices after loading it. Defaulted
        // because the existing aggregate initializers in the loaders pass only
        // the first few fields.
        std::map<std::string, std::shared_ptr<SolutionBlobCache<MySolution>>>* solutionSources
            = nullptr;

        // The ExternalUID stubs of the file being read, if it has any. Leaves
        // that name a stub index capture it.
        std::shared_ptr<ExternalSolutionResolver<MySolution>> externals;

        // What the stubs of the master reading this file reach through. A
        // placeholder keeps it, to point the stubs of the shard it loads at
        // this master.
        std::weak_ptr<ExternalSolutionMaster<MySolution>> externalMaster;
    };

    /**
 * Resolves a solution index against a load context, covering both layouts:
 * the eager `solutions` map for legacy files and the blob cache for indexed
 * ones. Returns nullptr for an unknown index so callers can raise a
 * load-time error, matching legacy behaviour.
 *
 * Nodes that rank across a whole index set use this and therefore materialize
 * their solutions at load. That is deliberate: in shipped gfx942 libraries
 * GranularitySelection and MLPClassification do not appear at all, and
 * Prediction only appears in small dedicated shards where it owns the entire
 * file, so per-node laziness would buy nothing there. Leaf nodes, which own
 * effectively all solutions, stay lazy via SingleSolutionLibrary.
 */
    template <typename MySolution>
    std::shared_ptr<MySolution> resolveContextSolution(LibraryIOContext<MySolution>* ctx,
                                                       int                           index)
    {
        if(ctx == nullptr)
            return std::shared_ptr<MySolution>();

        if(ctx->blobCache)
            return ctx->blobCache->get(index);

        if(ctx->solutions == nullptr)
            return std::shared_ptr<MySolution>();

        auto iter = ctx->solutions->find(index);
        if(iter == ctx->solutions->end())
            return std::shared_ptr<MySolution>();

        return iter->second;
    }

    /**
 * Like resolveContextSolution, but wraps the result in a
 * SingleSolutionLibrary — the lazy (blobCache) or eager (solution map)
 * form as appropriate.  Returns nullptr when the context is missing or
 * the index is not found; the caller decides the error message.
 */
    template <typename MyProblem, typename MySolution>
    std::shared_ptr<SingleSolutionLibrary<MyProblem, MySolution>>
        resolveSSLibrary(LibraryIOContext<MySolution>* ctx, int index)
    {
        using SSLib = SingleSolutionLibrary<MyProblem, MySolution>;

        if(ctx == nullptr || (ctx->solutions == nullptr && ctx->blobCache == nullptr))
            return nullptr;

        if(ctx->externals)
        {
            auto stub = ctx->externals->targets.find(index);
            if(stub != ctx->externals->targets.end())
                return std::make_shared<SSLib>(index, stub->second, ctx->externals);
        }

        if(ctx->blobCache)
        {
            if(!ctx->blobCache->contains(index))
                return nullptr;
            return std::make_shared<SSLib>(index, ctx->blobCache);
        }

        auto iter = ctx->solutions->find(index);
        if(iter == ctx->solutions->end())
            return nullptr;

        return std::make_shared<SSLib>(iter->second);
    }

    /**
 * \ingroup SolutionLibrary
 *
 * Root level library object. Contains all individual solutions in a map
 * for serialization purposes.
 */
    template <typename MyProblem, typename MySolution = typename MyProblem::Solution>
    struct MasterSolutionLibrary
        : public SolutionLibrary<MyProblem, MySolution>,
          public std::enable_shared_from_this<MasterSolutionLibrary<MyProblem, MySolution>>
    {
        static std::string Type()
        {
            return "Master";
        }
        std::string type() const override
        {
            return Type();
        }
        std::string description() const override
        {
            // For an indexed library `solutions` only holds what has been
            // materialized so far, so report the cache's total instead of
            // printing 0 for a fully loaded file.
            size_t count = solutions.size();
            if(blobCache)
                count = blobCache->size();

            if(library == nullptr)
                return concatenate(type(), " (", count, " solutions, next level: nullptr)");
            else
                return concatenate(
                    type(), " (", count, " solutions, next level: ", library->type(), ")");
        }

        /// NotPresent: no UID map file, as in an older or UID-free library.
        /// Failed: the file exists but could not be read or decoded.
        enum class UidMappingStatus
        {
            NotPresent,
            Loaded,
            Failed
        };

        std::string                   libraryDirectory;
        std::string                   suffix;
        std::map<int, std::string>    libraryMapping;
        std::string                     uidMappingPath;
        mutable std::once_flag          uidMappingLoad;
        mutable std::map<uint64_t, int> uidIndexMapping;
        mutable UidMappingStatus        uidMappingState = UidMappingStatus::NotPresent;
        mutable std::set<std::string> loadedFiles;

        mutable std::map<std::string, std::shared_ptr<SolutionLibrary<MyProblem, MySolution>>>
            indexLoadedLibraries;

        std::shared_ptr<SolutionLibrary<MyProblem, MySolution>> library;
        // Entries are never erased or replaced; resolvedSolutions relies on it.
        mutable SolutionMap<MySolution> solutions;
        std::string                     version;
        mutable std::mutex              solutionsGuard;
        // Indices resolveSolutionByIndex has returned, read without
        // solutionsGuard; written under it. Holds the objects `solutions` holds.
        mutable ReadMostlyMap<int, std::shared_ptr<MySolution>> resolvedSolutions;
        // Per-shard load mutexes for loadLibrary, keyed by file prefix and
        // guarded by solutionsGuard.
        mutable std::map<std::string, std::shared_ptr<std::mutex>> shardLoadMutexes;

        // Indexed-format state. `blobCache` serves this file's own solutions;
        // `solutionSources` collects the caches of lazily loaded shards, keyed by
        // file prefix. Keyed by shard rather than by solution index on purpose:
        // registering every index would rebuild the very table this format
        // exists to avoid, and only a handful of shards are ever resident. The
        // key also makes registration idempotent per shard, so a shard reached
        // through both loadLibrary and a placeholder cannot retain two blobs.
        std::shared_ptr<SolutionBlobCache<MySolution>> blobCache;
        mutable std::map<std::string, std::shared_ptr<SolutionBlobCache<MySolution>>>
            solutionSources;

        // This file's ExternalUID stubs; null when it has none.
        std::shared_ptr<ExternalSolutionResolver<MySolution>> externals;
        // Target index of every stub of the architecture's library, including
        // those in shards not yet loaded. externalTargetApplies walks no stubs
        // for any other index.
        std::set<int> externalTargets;
        // resolveSolutionByIndex of this master, for its stubs and those of
        // the shards its placeholders load, which hold it weakly.
        std::shared_ptr<ExternalSolutionMaster<MySolution>> externalMaster;

#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
        // Consulted by the master the caller queries, for GEMM queries only:
        // the grouped GEMM ones go to the shipped library alone. Shard masters
        // hold the same pointer but are never queried: placeholders call their
        // inner library directly.
        std::shared_ptr<LocalKernelLibrary<MyProblem, MySolution>> localLibrary
            = globalLocalKernelLibrary<MyProblem, MySolution>();
#endif

        MasterSolutionLibrary() = default;

        bool initLibraryMapping(const std::string& tensileLibPath)
        {
            // Invariant: tensileLibPath is the logical library name ending in a
            // single extension (".dat" or ".yaml"), never the compressed
            // ".dat.zlib" name. fileToMsgObject() resolves the ".zlib" variant
            // internally by appending it as a probe suffix, so callers always
            // pass the bare ".dat" name. extension()/stem() below rely on this:
            // a double-extension name would yield suffix ".zlib" and an arch of
            // "<arch>.dat", producing a wrong per-arch mapping path.
            fs::path path(tensileLibPath);
            libraryDirectory = path.parent_path().string();
            suffix           = path.extension().string();

            // Derive the arch from the master library filename, e.g.
            // "TensileLibrary_lazy_gfx1100.dat" -> "gfx1100", and load the
            // matching per-arch mapping file. Per-arch mapping files are
            // required so single-arch shard installs don't collide on a
            // shared "TensileLiteLibrary_lazy_Mapping.dat".
            std::string       stem   = path.stem().string();
            const std::string prefix = "TensileLibrary_lazy_";
            if(stem.compare(0, prefix.size(), prefix) != 0)
            {
                std::cout << "Cannot derive arch from " << tensileLibPath << std::endl;
                return false;
            }
            const std::string arch = stem.substr(prefix.size());
            path                   = fs::path(libraryDirectory)
                   / ("TensileLiteLibrary_lazy_" + arch + "_Mapping.dat");

            libraryMapping = LoadLibraryMapping(path.string());
            if(libraryMapping.empty())
            {
                std::cout << "No library mapping found at " << path.string() << std::endl;
                return false;
            }

            fs::path uidPath = fs::path(libraryDirectory)
                               / ("TensileLiteLibrary_lazy_" + arch + "_UidMapping.dat");
            uidMappingPath = uidPath.string();
            return true;
        }

        /// Only UID lookups use this map, and it has one entry per solution, so
        /// it is read on the first lookup instead of during library setup.
        std::map<uint64_t, int> const& uidMapping() const
        {
            std::call_once(uidMappingLoad, [this] {
                std::error_code ec;
                if(uidMappingPath.empty()
                   || (!fs::exists(uidMappingPath, ec)
                       && !fs::exists(uidMappingPath + ".zlib", ec)))
                    return;
                // TensileCreateLibrary writes no file rather than an empty map.
                uidIndexMapping = LoadUidMapping(uidMappingPath);
                if(uidIndexMapping.empty())
                {
                    uidMappingState = UidMappingStatus::Failed;
                    std::cerr << "Failed to load SolutionUID mapping from " << uidMappingPath
                              << std::endl;
                }
                else
                    uidMappingState = UidMappingStatus::Loaded;
            });
            return uidIndexMapping;
        }

        /// Loads the UID map on first use, like uidMapping().
        UidMappingStatus uidMappingStatus() const
        {
            uidMapping();
            return uidMappingState;
        }

        void loadLibrary(const int index) const
        {
            // TODO(#7080): point-key + upper_bound misses on above-largest and
            // gap-between-keys; switch to range-encoded mapping.
            auto it = libraryMapping.upper_bound(index);
            if(it == libraryMapping.begin())
            {
                if(Debug::Instance().printDataInit())
                {
                    std::cout << "Index " << index << " not in this arch's mapping range"
                              << std::endl;
                }
                return;
            }
            --it;
            std::string filePrefix = it->second;
            // load the file here directly and push the library for later use.
            // Loads of one shard are serialized so it is parsed once; shards
            // load in parallel. Lock order: shard mutex, then solutionsGuard.
            std::shared_ptr<std::mutex> shardMutex;
            {
                std::lock_guard<std::mutex> lock(solutionsGuard);
                if(loadedFiles.find(filePrefix) != loadedFiles.end())
                {
                    return;
                }
                auto& slot = shardLoadMutexes[filePrefix];
                if(!slot)
                    slot = std::make_shared<std::mutex>();
                shardMutex = slot;
            }
            std::lock_guard<std::mutex> shardLock(*shardMutex);
            {
                std::lock_guard<std::mutex> lock(solutionsGuard);
                if(loadedFiles.find(filePrefix) != loadedFiles.end())
                {
                    return;
                }
            }
            beforeShardLoaded(filePrefix);
            if(Debug::Instance().printDataInit())
            {
                std::cout << "Loading library for index " << index
                          << " from file: " << filePrefix << std::endl;
            }

            fs::path path(libraryDirectory);
            path = path / (filePrefix + suffix);

            auto newLibrary = LoadLibraryFile<MyProblem, MySolution>(path.string());
            auto mLibrary
                = dynamic_cast<MasterSolutionLibrary<MyProblem, MySolution>*>(newLibrary.get());

            // Nothing is recorded for a shard that did not load, so a later
            // lookup tries it again.
            if(mLibrary == nullptr || mLibrary->library == nullptr)
            {
                if(Debug::Instance().printDataInit())
                    std::cout << "Failed to load library for index " << index
                              << " from file: " << path.string() << std::endl;
                return;
            }

            using std::begin;
            using std::end;

            // Indexed shards publish solutions later; stamp the code-object
            // name on the cache so it is applied as each one is parsed.
            if(mLibrary->blobCache)
                mLibrary->blobCache->setCodeObjectFilename(filePrefix + ".co");

            // The shard master is dropped below, and a stub's target can be
            // in any shard, so the stubs resolve through this master.
            if(mLibrary->externals)
                mLibrary->externals->master = externalMaster;

            std::lock_guard<std::mutex> lock(solutionsGuard);
            if(loadedFiles.find(filePrefix) != loadedFiles.end())
            {
                return;
            }
            // Push to cache
            indexLoadedLibraries[filePrefix] = mLibrary->library;

            // Publish the shard's cache so index lookups can reach solutions
            // this shard owns but has not parsed yet. One entry per shard, not
            // per solution; keyed by prefix so this is idempotent even if a
            // placeholder loads the same shard independently.
            if(mLibrary->blobCache)
                solutionSources.emplace(filePrefix, mLibrary->blobCache);

            std::transform(begin(mLibrary->solutions),
                           end(mLibrary->solutions),
                           std::inserter(solutions, end(solutions)),
                           [this, filePrefix](auto& i) {
                               i.second->codeObjectFilename = filePrefix + ".co";
                               return i;
                           });
            loadedFiles.insert(filePrefix);

            if(Debug::Instance().printCodeObjectInfo())
            {
                std::cout << "load placeholder library " << path << std::endl
                          << mLibrary->solutions.size() << " solutions loaded" << std::endl;
            }
        }

        /// Single point of truth for turning a solution index into an object.
        ///
        /// `solutions` is only fully populated for legacy files. For an indexed
        /// file it starts empty and fills in as queries materialize solutions,
        /// so every index lookup has to be prepared to fall through to this
        /// file's blob cache or to a loaded shard's cache.
        std::shared_ptr<MySolution> resolveSolutionByIndex(const int index) const
        {
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            // Local kernels have no shard; loadLibrary would load an unrelated
            // one.
            if(isLocalKernelIndex(index))
                return localLibrary ? localLibrary->lookupIndex(index)
                                    : std::shared_ptr<MySolution>();
#endif
            if(auto const* resolved = resolvedSolutions.find(index))
            {
                assert(resolvedMatchesSolutions(index, *resolved));
                return *resolved;
            }

            // Idempotent, and a no-op unless this is a lazy-loading master.
            loadLibrary(index);

            {
                std::lock_guard<std::mutex> lock(solutionsGuard);
                auto                        iter = solutions.find(index);
                if(iter != solutions.end())
                {
                    if(iter->second)
                        resolvedSolutions.insert(index, iter->second);
                    return iter->second;
                }
            }

            std::shared_ptr<MySolution> solution;
            if(blobCache && blobCache->contains(index))
            {
                solution = blobCache->get(index);
            }
            else
            {
                std::map<std::string, std::shared_ptr<SolutionBlobCache<MySolution>>> sources;
                {
                    std::lock_guard<std::mutex> lock(solutionsGuard);
                    sources = solutionSources;
                }
                for(auto const& entry : sources)
                {
                    if(entry.second && entry.second->contains(index))
                    {
                        solution = entry.second->get(index);
                        break;
                    }
                }
            }

            if(!solution)
                return std::shared_ptr<MySolution>();

            // Publish so the workspace fixups below run once per solution and
            // later lookups take the map hit.
            std::lock_guard<std::mutex> lock(solutionsGuard);
            auto const& published = solutions.emplace(index, solution).first->second;
            if(published)
                resolvedSolutions.insert(index, published);
            return published;
        }

        /// Parses every solution this library can serve and publishes it into
        /// `solutions`.
        ///
        /// Materializing the caches is not enough on its own: leaf nodes resolve
        /// through a cache and never touch `solutions`, so for an indexed file
        /// that map stays empty however much has been parsed. Enumeration
        /// consumers index it directly, so they need it populated.
        ///
        /// For enumeration paths only. Anything measuring selection latency must
        /// not call this, or it pays the very cost the indexed layout defers.
        void materializeAllSolutions() const
        {
            // A lazy master starts with only the mapping; neither a cache nor a
            // loaded shard exists until a lookup descends into one. Enumeration
            // is the one caller that needs every shard, so resolve each mapping
            // boundary before collecting the cache sources below. loadLibrary()
            // deduplicates prefixes, which also covers mappings with multiple
            // ranges served by the same file.
            for(auto const& entry : libraryMapping)
                loadLibrary(entry.first);

            std::vector<std::shared_ptr<SolutionBlobCache<MySolution>>> sources;
            if(blobCache)
                sources.push_back(blobCache);
            {
                std::lock_guard<std::mutex> lock(solutionsGuard);
                for(auto const& entry : solutionSources)
                    sources.push_back(entry.second);
            }

            for(auto const& source : sources)
            {
                if(!source)
                    continue;

                source->materializeAll();

                // Collected before taking the map lock: get() takes the cache's
                // own lock, and no other path nests these two.
                std::vector<std::pair<int, std::shared_ptr<MySolution>>> parsed;
                parsed.reserve(source->size());
                for(int index : source->indices())
                {
                    if(auto solution = source->get(index))
                        parsed.emplace_back(index, solution);
                }

                std::lock_guard<std::mutex> lock(solutionsGuard);
                for(auto const& entry : parsed)
                    solutions.emplace(entry.first, entry.second);
            }
        }

        /// resolveSolutionByIndex, limited to solutions that can run on
        /// `hardware`. The shipped library holds only this architecture's
        /// kernels, but the local kernel library is shared by every device in the
        /// process and its kernels are pinned to the processor they were
        /// registered for.
        std::shared_ptr<MySolution> resolveSolutionByIndex(Hardware const& hardware,
                                                           const int       index) const
        {
            auto solution = resolveSolutionByIndex(index);
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            if(solution && isLocalKernelIndex(index) && !(*solution->hardwarePredicate)(hardware))
                return std::shared_ptr<MySolution>();
#endif
            return solution;
        }

        /**
         * Whether an ExternalUID stub of a file selected for `hardware` has
         * stood for the solution at `index` in a query of this master. Such a
         * target runs on `hardware` although its own hardware predicate, from
         * the file that holds it, is for other hardware.
         *
         * @param index    The target's solution index.
         * @param hardware The hardware to run on.
         * @return True once a query on `hardware` has reached such a stub.
         * @throws Nothing beyond allocation failure.
         */
        bool externalTargetReached(const int index, Hardware const& hardware) const
        {
            return externalMaster && externalMaster->reached(index, hardware);
        }

        /**
         * Whether an ExternalUID stub of a file selected for `hardware`, in a
         * table for `problem`'s GEMM type, names the solution at `index`. The
         * answer does not depend on earlier queries: when no query has reached
         * such a stub yet, as for a saved algorithm replayed in a new process,
         * the stubs of that GEMM type on `hardware` are walked once, for every
         * target of that type. No stub is walked for an index that no stub of
         * the library names.
         *
         * @param problem  The problem to run.
         * @param hardware The hardware to run on.
         * @param index    The target's solution index.
         * @return True when such a stub names the target; false also when the
         *         target is missing or of another GEMM type than `problem`.
         * @throws What loading a shard throws.
         */
        bool externalTargetApplies(MyProblem const& problem,
                                   Hardware const&  hardware,
                                   const int        index) const
        {
            if(!externalMaster || !externalTargets.count(index))
                return false;
            // The walk settles every target of the problem's GEMM type, so
            // only a problem of the target's type can settle this one.
            auto target = resolveSolutionByIndex(index);
            if(!target || !isGemmTypeSame(*target, problem))
                return externalMaster->reached(index, hardware);
            // The walk visits only the tables of the problem's operation, and
            // a GEMM type covers both a transpose and its conjugate.
            auto const walkKey
                = concatenate(gemmTypeKey(problem), '|', problem.operationIdentifier());
            return externalMaster->reachedAfterWalk(index, hardware, walkKey, [&] {
                static_cast<void>(library->findAllSolutions(
                    problem, hardware, SolutionLibrarySearchType::GEMM_TYPE_ONLY));
            });
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(MyProblem const& problem,
                                                               Hardware const&  hardware,
                                                               const int index) const override
        {
            auto solution = resolveSolutionByIndex(hardware, index);
            if(!solution)
            {
                return std::shared_ptr<MySolution>();
            }
            solution->ensureRequiredHostWorkspaceSize(problem, hardware);
            return solution;
        }

        /// getSolutionByIndex for a caller that uses the solution only during
        /// the call. A resolved index is returned without touching its
        /// reference count: resolvedSolutions keeps it for the library's
        /// lifetime. Any other index, including every local-kernel index, is
        /// resolved by getSolutionByIndex and also returned in `owner`.
        MySolution const* getSolutionByIndexForCall(MyProblem const&             problem,
                                                    Hardware const&              hardware,
                                                    const int                    index,
                                                    std::shared_ptr<MySolution>& owner) const
        {
            auto const* resolved = resolvedSolutions.find(index);
            if(!resolved)
            {
                owner = getSolutionByIndex(problem, hardware, index);
                return owner.get();
            }
            (*resolved)->ensureRequiredHostWorkspaceSize(problem, hardware);
            return resolved->get();
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(Hardware const& hardware,
                                                               const int       index) const override
        {
            auto solution = resolveSolutionByIndex(hardware, index);
            if(!solution)
            {
                return std::shared_ptr<MySolution>();
            }

            TensileLite::TensorOps nop;

            if(solution->requiredHostWorkspaceSizePerProblem == static_cast<size_t>(-1))
            {
                const auto& pt = solution->problemType;

                bool isComplexInput
                    = (pt.aType == rocisa::DataType::ComplexFloat || pt.aType == rocisa::DataType::ComplexDouble);
                    
                rocisa::DataType alphaBetaType = isComplexInput ? pt.aType : pt.computeType;

                auto problem
                    = MyProblem::createDefaultProblem(solution->problemType.transA,
                                                      solution->problemType.transB,
                                                      solution->problemType.aType,
                                                      solution->problemType.bType,
                                                      solution->problemType.cType,
                                                      solution->problemType.dType,
                                                      alphaBetaType,
                                                      alphaBetaType,
                                                      solution->problemType.computeInputTypeA,
                                                      solution->problemType.computeInputTypeB,
                                                      solution->problemType.computeType,
                                                      1.0,
                                                      1.0,
                                                      solution->problemType.useBias,
                                                      solution->problemType.useGradient,
                                                      solution->problemType.biasDataTypeWhiteList,
                                                      solution->problemType.biasSrcWhiteList,
                                                      solution->problemType.groupedGemm,
                                                      std::numeric_limits<size_t>::max(),
                                                      nop,
                                                      nop,
                                                      nop,
                                                      nop,
                                                      solution->problemType.useGateResidual,
                                                      solution->problemType.gateResidualDataTypeWhiteList);
                solution->ensureRequiredHostWorkspaceSize(problem, hardware);
            }
            return solution;
        }

        /// Finds a solution by SolutionUID: a registered local kernel that kept
        /// its UID (see LocalKernelLibrary::addSolutions), on the processor it
        /// is pinned to, or else a shipped solution, through this arch's UID
        /// map. JIT kernels are in neither, so they are never returned. Returns
        /// null when the UID is unknown and when the map is absent or failed to
        /// load; uidMappingStatus() tells those apart. A failed load is not
        /// retried for the life of the process. A map entry whose solution
        /// stores another UID, as in a map left from another build, is treated
        /// as unknown, so it never runs another kernel.
        std::shared_ptr<MySolution> getSolutionByUid(MyProblem const& problem,
                                                     Hardware const&  hardware,
                                                     uint64_t         uid) const
        {
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            if(const int local = localLibrary ? localLibrary->indexOfUid(uid) : -1; local >= 0)
                return getSolutionByIndex(problem, hardware, local);
#endif
            auto const& mapping = uidMapping();
            auto        it      = mapping.find(uid);
            if(it == mapping.end())
                return {};
            return solutionWithUid(getSolutionByIndex(problem, hardware, it->second), uid);
        }

        /// As above, for a caller without a problem, like
        /// getSolutionByIndex(hardware, index).
        std::shared_ptr<MySolution> getSolutionByUid(Hardware const& hardware,
                                                     uint64_t        uid) const
        {
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            if(const int local = localLibrary ? localLibrary->indexOfUid(uid) : -1; local >= 0)
                return getSolutionByIndex(hardware, local);
#endif
            auto const& mapping = uidMapping();
            auto        it      = mapping.find(uid);
            if(it == mapping.end())
                return {};
            return solutionWithUid(getSolutionByIndex(hardware, it->second), uid);
        }

        /// The solution the UID map found for `uid`, or null when it stores another UID.
        static std::shared_ptr<MySolution> solutionWithUid(std::shared_ptr<MySolution> solution,
                                                           uint64_t                    uid)
        {
            if(solution && solution->solutionUid != uid)
                return {};
            return solution;
        }

        virtual std::shared_ptr<MySolution> findBestSolution(MyProblem const& problem,
                                                             Hardware const&  hardware,
                                                             double*          fitness
                                                             = nullptr) const override
        {
            clearQueryMatches(problem);
            if(Debug::Instance().printSolutionSelectionTime())
            {
                auto start  = std::chrono::steady_clock::now();
                auto result = findBestSolution_runner(problem, hardware, fitness);
                auto end    = std::chrono::steady_clock::now();

                double time = std::chrono::duration<double, std::micro>(end - start).count();
                std::cout << "Solution selection time: " << time << " us" << std::endl;

                return result;
            }
            else
            {
                return findBestSolution_runner(problem, hardware, fitness);
            }
        }

        std::shared_ptr<MySolution> findBestSolution_runner(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            double* fitness = nullptr) const
        {
            const int                   solution_index = Debug::Instance().getSolutionIndex();
            std::shared_ptr<MySolution> rv;

            if(solution_index >= 0)
            {
                std::cout << "Tensile will use solution index: " << solution_index << std::endl;
                std::cout
                    << "Warning: Tensile will only work for a particular transpose and data type."
                    << std::endl;
                std::cout << "Set TENSILE_SOLUTION_INDEX to a negative number to restore the "
                             "default behavior."
                          << std::endl;
                {
                    // Indexed libraries keep unparsed solutions out of
                    // `solutions`; the resolver walks the cache.
                    auto selected_solution = resolveSolutionByIndex(solution_index);
                    if(!selected_solution)
                    {
                        std::cout << "Solution index " << solution_index
                                  << " not found in this library." << std::endl;
                        return nullptr;
                    }
                    Task task(hardware, problem, *(selected_solution));
                    if((*selected_solution->problemPredicate)(problem)
                       && (*selected_solution->taskPredicate)(task)
                       && ((*selected_solution->hardwarePredicate)(hardware)
                           || externalTargetApplies(problem, hardware, solution_index))
                       && selected_solution->deviceScalarAlphaSupported(problem))
                        rv = selected_solution;
                    else
                        return nullptr;
                }
            }
            else
            {
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
                if(localLibrary && (rv = localLibrary->findExact(problem, hardware)))
                {
                    if(fitness)
                        *fitness = 0.0;
                    recordQueryMatch(problem, rv->index, MySolution::MatchingTag::Equal);
                }
                else
#endif
                    rv = library->findBestSolution(problem, hardware, fitness);
            }

            if(Debug::Instance().printLibraryLogicIndex())
            {
                if(rv)
                    std::cout << "Library logic solution index of winning solution: "
                              << rv->libraryLogicIndex << std::endl;
                else
                    std::cout << "No solution found" << std::endl;
            }
            return rv;
        }
        virtual SolutionSet<MySolution>
            findAllSolutions(MyProblem const&          problem,
                             Hardware const&           hardware,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            auto rv = library->findAllSolutions(problem, hardware, searchType);
            if(localLibrary)
            {
                auto local = localLibrary->findAll(problem, hardware, searchType);
                rv.insert(local.begin(), local.end());
            }
            return rv;
#else
            return library->findAllSolutions(problem, hardware, searchType);
#endif
        }

        virtual SolutionSet<MySolution>
            findAllSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        SolutionLibrarySearchType     searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            return library->findAllSolutionsGroupedGemm(problems, hardware, searchType);
        }

        virtual SolutionVector<MySolution> findTopSolutions(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            int numSolutions) const override
        {
            clearQueryMatches(problem);
            if(Debug::Instance().printSolutionSelectionTime())
            {
                auto   start  = std::chrono::steady_clock::now();
                auto   result = findTopSolutions_runner(problem, hardware, numSolutions);
                auto   end    = std::chrono::steady_clock::now();
                double time   = std::chrono::duration<double, std::micro>(end - start).count();
                std::cout << "Solution selection time: " << time << " us" << std::endl;

                return result;
            }
            else
            {
                return findTopSolutions_runner(problem, hardware, numSolutions);
            }
        }

        SolutionVector<MySolution> findTopSolutions_runner(MyProblem const& problem,
                                                           Hardware const&  hardware,
                                                           int              numSolutions) const
        {
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            // The mapped kernel goes first and the shipped library fills the
            // rest. It cannot appear twice: the shipped library never holds a
            // local kernel.
            std::shared_ptr<MySolution> local;
            if(localLibrary && numSolutions > 0)
                local = localLibrary->findExact(problem, hardware);
            if(local)
            {
                recordQueryMatch(problem, local->index, MySolution::MatchingTag::Equal);
                SolutionVector<MySolution> rv{local};
                if(numSolutions == 1)
                    return rv;
                auto rest = library->findTopSolutions(problem, hardware, numSolutions - 1);
                rv.insert(rv.end(), rest.begin(), rest.end());
                return rv;
            }
#endif
            return library->findTopSolutions(problem, hardware, numSolutions);
        }

        virtual SolutionVector<MySolution>
            findTopSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        int                           numSolutions) const override
        {
            return library->findTopSolutionsGroupedGemm(problems, hardware, numSolutions);
        }

    private:
        bool resolvedMatchesSolutions(int index, std::shared_ptr<MySolution> const& resolved) const
        {
            std::lock_guard<std::mutex> lock(solutionsGuard);
            auto                        iter = solutions.find(index);
            return iter != solutions.end() && iter->second == resolved;
        }

    protected:
        // Runs in loadLibrary under the shard's load mutex, before the shard
        // file is parsed. If it throws, nothing is registered.
        virtual void beforeShardLoaded(std::string const& /*filePrefix*/) const {}
    };

    /**
     * Load a library file to query it directly, as hipBLASLt does. A lazy
     * MessagePack master, TensileLibrary_lazy_<arch>.dat, also loads its
     * index-to-shard mapping: without it, an index lookup, such as an
     * ExternalUID stub's target in a shard not loaded yet, finds nothing.
     *
     * The file may be named by its compressed ".dat.zlib" name, which the
     * loader accepts; the mapping is found from the logical ".dat" name. The
     * mapping file is MessagePack, which a YAML build cannot read, so a YAML
     * master loads its shards by name only, as it always has.
     *
     * @param filename The library file.
     * @return The master, or null when the file does not load as one.
     * @throws std::runtime_error When a lazy MessagePack master's mapping does
     *         not load.
     */
    template <typename MyProblem, typename MySolution = typename MyProblem::Solution>
    std::shared_ptr<MasterSolutionLibrary<MyProblem, MySolution>>
        LoadMasterLibraryFile(std::string const& filename)
    {
        auto master = std::dynamic_pointer_cast<MasterSolutionLibrary<MyProblem, MySolution>>(
            LoadLibraryFile<MyProblem, MySolution>(filename));

        fs::path logical(filename);
        if(logical.extension() == ".zlib")
            logical.replace_extension();
        const bool lazy = logical.extension() == ".dat"
                          && logical.stem().string().rfind("TensileLibrary_lazy_", 0) == 0;
        if(master && lazy && !master->initLibraryMapping(logical.string()))
            throw std::runtime_error("Cannot load the solution index mapping of " + filename);
        return master;
    }

} // namespace TensileLite
