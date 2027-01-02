/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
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

#include <Tensile/CachingLibrary.hpp>
#include <Tensile/Debug.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/SolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>

#include <algorithm>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    // Which placeholder libraries should be initialized at start
    // To be extended in the future
    enum class LazyLoadingInit
    {
        None,
        gfx803,
        gfx900,
        gfx906,
        gfx908,
        gfx90a,
        gfx940,
        gfx941,
        gfx942,
        gfx950,
        gfx1010,
        gfx1011,
        gfx1012,
        gfx1030,
        gfx1031,
        gfx1032,
        gfx1034,
        gfx1035,
        gfx1100,
        gfx1101,
        gfx1102,
        gfx1103,
        gfx1150,
        gfx1151,
        gfx1152,
        gfx1153,
        gfx1170,
        gfx1171,
        gfx1200,
        gfx1201,
        gfx1250,
        gfx1250_strict,
        gfx1251,
        All
    };

    //Regex patterns for initializing libraries on startup
    inline std::string RegexPattern(LazyLoadingInit condition)
    {
        switch(condition)
        {
        case LazyLoadingInit::All:
            return "TensileLibrary_*";
        case LazyLoadingInit::gfx803:
            return "TensileLibrary_*_gfx803";
        case LazyLoadingInit::gfx900:
            return "TensileLibrary_*_gfx900";
        case LazyLoadingInit::gfx906:
            return "TensileLibrary_*_gfx906";
        case LazyLoadingInit::gfx908:
            return "TensileLibrary_*_gfx908";
        case LazyLoadingInit::gfx90a:
            return "TensileLibrary_*_gfx90a";
        case LazyLoadingInit::gfx940:
            return "TensileLibrary_*_gfx940";
        case LazyLoadingInit::gfx941:
            return "TensileLibrary_*_gfx941";
        case LazyLoadingInit::gfx942:
            return "TensileLibrary_*_gfx942";
        case LazyLoadingInit::gfx950:
            return "TensileLibrary_*_gfx950";
        case LazyLoadingInit::gfx1010:
            return "TensileLibrary_*_gfx1010";
        case LazyLoadingInit::gfx1011:
            return "TensileLibrary_*_gfx1011";
        case LazyLoadingInit::gfx1012:
            return "TensileLibrary_*_gfx1012";
        case LazyLoadingInit::gfx1030:
            return "TensileLibrary_*_gfx1030";
        case LazyLoadingInit::gfx1031:
            return "TensileLibrary_*_gfx1031";
        case LazyLoadingInit::gfx1032:
            return "TensileLibrary_*_gfx1032";
        case LazyLoadingInit::gfx1034:
            return "TensileLibrary_*_gfx1034";
        case LazyLoadingInit::gfx1035:
            return "TensileLibrary_*_gfx1035";
        case LazyLoadingInit::gfx1100:
            return "TensileLibrary_*_gfx1100";
        case LazyLoadingInit::gfx1101:
            return "TensileLibrary_*_gfx1101";
        case LazyLoadingInit::gfx1102:
            return "TensileLibrary_*_gfx1102";
        case LazyLoadingInit::gfx1103:
            return "TensileLibrary_*_gfx1103";
        case LazyLoadingInit::gfx1150:
            return "TensileLibrary_*_gfx1150";
        case LazyLoadingInit::gfx1151:
            return "TensileLibrary_*_gfx1151";
        case LazyLoadingInit::gfx1152:
            return "TensileLibrary_*_gfx1152";
        case LazyLoadingInit::gfx1153:
            return "TensileLibrary_*_gfx1153";
        case LazyLoadingInit::gfx1170:
            return "TensileLibrary_*_gfx1170";
        case LazyLoadingInit::gfx1171:
            return "TensileLibrary_*_gfx1171";
        case LazyLoadingInit::gfx1200:
            return "TensileLibrary_*_gfx1200";
        case LazyLoadingInit::gfx1201:
            return "TensileLibrary_*_gfx1201";
        case LazyLoadingInit::gfx1250:
            return "TensileLibrary_*_gfx1250";
        // These two share an ISA but not an ELF machine code, so neither may
        // preload the other's libraries. Callers match this whole-string, so the
        // pattern above stops at the bare name and this one requires the suffix.
        case LazyLoadingInit::gfx1250_strict:
            return "TensileLibrary_*_gfx1250-strict";
        case LazyLoadingInit::gfx1251:
            return "TensileLibrary_*_gfx1251";
        case LazyLoadingInit::None:
            return "";
        }
        return "";
    }

    inline std::string loadFailureMessage(std::string const& path)
    {
        std::string message = "Failed to load TensileLite library shard " + path;
#ifdef _WIN32
        // Without long-path support, Windows cannot open a path of MAX_PATH
        // (260) characters or more, and the open fails the same way as for a
        // missing file.
        if(path.size() >= 260)
            message += " (the path is " + std::to_string(path.size())
                       + " characters, at or over the Windows MAX_PATH limit of 260)";
#endif
        return message;
    }

    template <typename MyProblem, typename MySolution = typename MyProblem::Solution>
    struct PlaceholderLibrary : public SolutionLibrary<MyProblem, MySolution>
    {
        mutable std::shared_ptr<SolutionLibrary<MyProblem, MySolution>> library;
        mutable std::set<std::string>*                                  loadedFiles;
        mutable SolutionMap<MySolution>*                                masterSolutions;
        mutable std::mutex*                                             solutionsGuard;
        mutable std::once_flag                                          lazyLoadOnce;
        std::string                                                     filePrefix;

        // Where to publish an indexed shard's blob cache, keyed by file prefix,
        // so the owning master can resolve indices this shard has not parsed
        // yet. Without it the shard loads but its solutions stay unreachable by
        // index.
        mutable std::map<std::string, std::shared_ptr<SolutionBlobCache<MySolution>>>*
            solutionSources = nullptr;
        std::string                                                     suffix;
        std::string                                                     libraryDirectory;

        mutable std::map<std::string, std::shared_ptr<SolutionLibrary<MyProblem, MySolution>>>*
            indexLoadedLibraries;

        PlaceholderLibrary() = default;

        // Loads the shard the first time it is needed and returns the published
        // library. A caller that arrives while the load is running waits for it.
        // After that, this is a pointer copy. The search runs on the returned
        // pointer, not under the load.
        std::shared_ptr<SolutionLibrary<MyProblem, MySolution>> loadPlaceholderLibrary() const
        {
            std::call_once(lazyLoadOnce, [this] {
                std::string path       = (libraryDirectory + "/" + filePrefix + suffix).c_str();
                auto        newLibrary = LoadLibraryFile<MyProblem, MySolution>(path);
                auto        mLibrary
                    = dynamic_cast<MasterSolutionLibrary<MyProblem, MySolution>*>(newLibrary.get());

                // Throwing leaves lazyLoadOnce unset, so the next lookup retries
                // the load instead of using a library that is not there.
                if(mLibrary == nullptr || mLibrary->library == nullptr)
                {
                    // The public API reports this as an internal error and drops
                    // the message, so it is printed here too.
                    auto message = loadFailureMessage(path);
                    if(Debug::Instance().printDataInit())
                        std::cout << message << std::endl;
                    throw std::runtime_error(message);
                }

                // Indexed shards publish solutions later; stamp the name on
                // the cache so it is applied as each one is parsed.
                if(mLibrary->blobCache)
                    mLibrary->blobCache->setCodeObjectFilename(getCodeObjectFileName());

                // Everything this load registers is built here first and merged
                // into the master at the end. A throw before the merge leaves the
                // master unchanged, so the retry that call_once makes registers
                // the tree it loads and not one left over from this attempt.
                SolutionMap<MySolution> newSolutions;
                std::set<std::string>   newFiles;
                std::map<std::string, std::shared_ptr<SolutionBlobCache<MySolution>>>
                    newSources;

                std::shared_ptr<SolutionLibrary<MyProblem, MySolution>> published;
                {
                    std::lock_guard<std::mutex> lock(*solutionsGuard);

                    const bool fileLoaded = loadedFiles->count(filePrefix) != 0;
                    auto       adopted    = fileLoaded ? indexLoadedLibraries->find(filePrefix)
                                                       : indexLoadedLibraries->end();

                    if(adopted != indexLoadedLibraries->end())
                    {
                        // Adopting the tree the master loaded means adopting the
                        // cache the master already published; ours is dropped.
                        published = adopted->second;

                        if(Debug::Instance().printCodeObjectInfo())
                            std::cout << "load placeholder library " << filePrefix
                                      << " from MasterLibrary cache" << std::endl;
                    }
                    else
                    {
                        // Publishes this shard's cache so the owning master can
                        // resolve indices the shard has not parsed yet. Keyed by
                        // prefix, so a shard the master already published is not
                        // registered twice -- two caches for one shard would
                        // retain two copies of its blob and hand out two objects
                        // for the same solution index.
                        if(mLibrary->blobCache && solutionSources != nullptr)
                            newSources.emplace(filePrefix, mLibrary->blobCache);

                        // When the file is already recorded, this shard keeps its
                        // own tree, so its cache is the one the leaves reference.
                        if(!fileLoaded)
                        {
                            for(auto const& entry : mLibrary->solutions)
                            {
                                entry.second->codeObjectFilename = getCodeObjectFileName();
                                newSolutions.insert(entry);
                            }
                            newFiles.insert(filePrefix);

                            if(Debug::Instance().printCodeObjectInfo())
                                std::cout << "load placeholder library " << path << std::endl
                                          << mLibrary->solutions.size()
                                          << " solutions loaded" << std::endl;
                        }
                        published = mLibrary->library;
                    }

                    beforeLibraryRegistered();

                    // Nothing below allocates or throws: merge moves nodes and
                    // keeps entries the master already has.
                    if(adopted != indexLoadedLibraries->end())
                        indexLoadedLibraries->erase(adopted);
                    if(solutionSources != nullptr)
                        solutionSources->merge(newSources);
                    masterSolutions->merge(newSolutions);
                    loadedFiles->merge(newFiles);
                }

                // A shard file is loaded as a master of its own, so its library
                // arrives wrapped in a CachingLibrary. A lookup reaches this
                // placeholder only when the owning master's cache has missed, so
                // that second cache would keep another copy of every problem and
                // could answer nothing but a top-up of a list the master holds
                // (rocm-libraries#18411). Publish the library inside it.
                if(auto cache
                   = std::dynamic_pointer_cast<CachingLibrary<MyProblem, MySolution>>(published))
                {
                    if(auto inner = cache->library())
                        published = std::move(inner);
                }

                // Stored after this load has registered the shard. The hook runs
                // immediately after that store.
                library = std::move(published);
                afterLibraryPublished();
            });

            return library;
        }

        std::string getCodeObjectFileName() const
        {
            return filePrefix + ".co";
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(MyProblem const& problem,
                                                               Hardware const&  hardware,
                                                               const int index) const override
        {
            auto lib = loadPlaceholderLibrary();

            auto solution = lib->getSolutionByIndex(problem, hardware, index);

            if(solution)
                solution->codeObjectFilename = getCodeObjectFileName();

            return solution;
        }

        virtual std::shared_ptr<MySolution> findBestSolution(MyProblem const& problem,
                                                             Hardware const&  hardware,
                                                             double*          fitness
                                                             = nullptr) const override
        {
            auto lib = loadPlaceholderLibrary();

            auto solution = lib->findBestSolution(problem, hardware, fitness);

            if(solution)
                solution->codeObjectFilename = getCodeObjectFileName();

            return solution;
        }

        /**
         * Returns all `Solution` objects that are capable of correctly solving this
         * `problem` on this `hardware`.
         *
         * May return an empty set if no such object exists.
         */
        virtual SolutionSet<MySolution>
            findAllSolutions(MyProblem const&          problem,
                             Hardware const&           hardware,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            auto lib = loadPlaceholderLibrary();

            auto solutions = lib->findAllSolutions(problem, hardware, searchType);

            for(auto& solution : solutions)
            {
                solution->codeObjectFilename = getCodeObjectFileName();
            }

            return solutions;
        }

        virtual SolutionSet<MySolution>
            findAllSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        SolutionLibrarySearchType     searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            auto lib = loadPlaceholderLibrary();

            auto solutions = lib->findAllSolutionsGroupedGemm(problems, hardware, searchType);

            for(auto& solution : solutions)
            {
                solution->codeObjectFilename = getCodeObjectFileName();
            }

            return solutions;
        }

        virtual SolutionVector<MySolution> findTopSolutions(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            int numSolutions) const override
        {
            auto lib = loadPlaceholderLibrary();

            auto solutions = lib->findTopSolutions(problem, hardware, numSolutions);

            for(auto& solution : solutions)
            {
                solution->codeObjectFilename = getCodeObjectFileName();
            }

            return solutions;
        }

        virtual SolutionVector<MySolution>
            findTopSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        int                           numSolutions) const override
        {
            auto lib = loadPlaceholderLibrary();

            auto solutions = lib->findTopSolutionsGroupedGemm(problems, hardware, numSolutions);

            for(auto& solution : solutions)
            {
                solution->codeObjectFilename = getCodeObjectFileName();
            }
            return solutions;
        }

        static std::string Type()
        {
            return "Placeholder";
        }

        virtual std::string type() const override
        {
            return Type();
        }

        virtual std::string description() const override
        {
            return this->type();
        }

        // Get the library filename for debug output
        virtual std::string getLibraryFileName() const override
        {
            return filePrefix + suffix;
        }

    protected:
        // Runs under solutionsGuard once this load has decided what to register
        // and before the master is changed. If it throws, nothing is registered
        // and the next lookup loads the shard again.
        virtual void beforeLibraryRegistered() const {}

        // Runs after `library` is stored. This load has already published the
        // shard cache and recorded the file. Indexed solutions stay in that
        // cache until a lookup parses them. It cannot throw: once `library` is
        // stored, a retry would load the shard a second time.
        virtual void afterLibraryPublished() const noexcept {}
    };

} // namespace TensileLite

