/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2023 Advanced Micro Devices, Inc. All rights reserved.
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

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <list>
#include <shared_mutex>
#include <unordered_map>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/SolutionLibrary.hpp>

#include <Tensile/AMDGPU_Detail.hpp>
#include <Tensile/ContractionProblem_Detail.hpp>
#include <Tensile/TensorDescriptor_Detail.hpp>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    template <typename Value, typename Key, typename... Keys>
    struct MultiLevelMap
    {
        using type = typename MultiLevelMap<std::unordered_map<Key, Value>, Keys...>::type;
    };

    template <typename Value, typename Key>
    struct MultiLevelMap<Value, Key>
    {
        using type = std::unordered_map<Key, Value>;
    };

    /**
     * Thread-safe multi-valued cache.
     *
     * Note that due to a quirk with templates, the order of the keys in find() and add() is *opposite* of that in the type.
     *
     * e.g.
     *
     *     CacheMap<int, float, std::string> myCache
     *     myCache.find("foo", 1.4); // great
     *     myCache.find(1.4, "foo"); // error!
     */
    inline size_t parseMaxCacheEntries(const char* env, size_t defaultMax = 4096)
    {
        if(!env || *env == '\0')
            return defaultMax;

        // Reject negative numbers since strtoull would wrap them around.
        const char* p = env;
        while(*p == ' ' || *p == '\t')
            ++p;
        if(*p == '-' || *p == '\0')
            return defaultMax;

        errno                     = 0;
        char*              end    = nullptr;
        unsigned long long parsed = std::strtoull(p, &end, 10);
        if(errno != 0 || end == p || *end != '\0')
            return defaultMax;

        return static_cast<size_t>(parsed);
    }

    inline size_t defaultMaxCacheEntries()
    {
        static const size_t maxEntries
            = parseMaxCacheEntries(std::getenv("TENSILE_MAX_CACHE_SIZE"));
        return maxEntries;
    }

    template <typename Value, typename... Keys>
    class CacheMap
    {
        using EvictFn = std::function<void()>;
        using LruList = std::list<EvictFn>;

        struct CacheEntry
        {
            Value                      value;
            typename LruList::iterator lruIter;
        };

        using Map = typename MultiLevelMap<CacheEntry, Keys...>::type;

    public:
        CacheMap(Value const& nullValue, size_t maxEntries = defaultMaxCacheEntries())
            : m_nullValue(nullValue)
            , m_maxEntries(maxEntries)
            , m_lookupEfficiency(Debug::Instance().printLookupEfficiency())
            , m_lookups(0)
            , m_hits(0)

        {
        }

        ~CacheMap()
        {
            if(m_lookupEfficiency)
                std::cout << "CacheMap: " << m_hits << "/" << m_lookups << " cache hits"
                          << std::endl;
        }

        size_t size() const
        {
            std::shared_lock<std::shared_timed_mutex> lock(m_mutex);
            return m_lru.size();
        }

        size_t maxEntries() const
        {
            return m_maxEntries;
        }

        template <typename... Ks>
        Value find(Ks const&... keys)
        {
            Value rv        = m_nullValue;
            bool  needTouch = false;

            if(m_maxEntries != 0)
            {
                {
                    std::shared_lock<std::shared_timed_mutex> lock(m_mutex);
                    if(auto const* entry = find_impl(m_map, keys...))
                    {
                        rv = entry->value;
                        // Avoid upgrading to an exclusive lock if already MRU.
                        needTouch = (entry->lruIter != m_lru.begin());
                    }
                }

                if(needTouch)
                {
                    std::lock_guard<std::shared_timed_mutex> lock(m_mutex);
                    if(auto* entry = find_impl(m_map, keys...))
                    {
                        m_lru.splice(m_lru.begin(), m_lru, entry->lruIter);
                        rv = entry->value;
                    }
                }
            }

            if(m_lookupEfficiency)
            {
                m_lookups.fetch_add(1, std::memory_order_relaxed);
                if(rv != m_nullValue)
                    m_hits.fetch_add(1, std::memory_order_relaxed);
            }

            return rv;
        }

        template <typename... Ks>
        void add(Value const& value, Ks const&... ks)
        {
            if(m_maxEntries == 0)
                return;

            std::lock_guard<std::shared_timed_mutex> lock(m_mutex);

            if(auto* entry = find_impl(m_map, ks...))
            {
                entry->value = value;
                m_lru.splice(m_lru.begin(), m_lru, entry->lruIter);
                return;
            }

            evictIfFull();
            auto eraseFn  = add_new_impl(m_map, value, ks...);
            m_lru.front() = std::move(eraseFn);
        }

        // Keeps the stored value when preferIncoming is false. The check and
        // the write share this lock.
        template <typename PreferIncoming, typename... Ks>
        void addIfPreferred(Value const& incoming, PreferIncoming preferIncoming, Ks const&... ks)
        {
            if(m_maxEntries == 0)
                return;

            std::lock_guard<std::shared_timed_mutex> lock(m_mutex);

            if(auto* entry = find_impl(m_map, ks...))
            {
                if(preferIncoming(entry->value, incoming))
                    entry->value = incoming;
                m_lru.splice(m_lru.begin(), m_lru, entry->lruIter);
                return;
            }

            evictIfFull();
            auto eraseFn  = add_new_impl(m_map, incoming, ks...);
            m_lru.front() = std::move(eraseFn);
        }

    private:
        template <typename SubMap, typename K>
        CacheEntry const* find_impl(SubMap const& map, K const& key) const
        {
            auto iter = map.find(key);

            if(iter == map.end())
                return nullptr;

            return &iter->second;
        }

        template <typename SubMap, typename K, typename... Ks>
        CacheEntry const* find_impl(SubMap const& map, K const& key, Ks const&... ks) const
        {
            auto iter = map.find(key);

            if(iter == map.end())
                return nullptr;

            return find_impl(iter->second, ks...);
        }

        template <typename SubMap, typename K>
        CacheEntry* find_impl(SubMap& map, K const& key)
        {
            auto iter = map.find(key);

            if(iter == map.end())
                return nullptr;

            return &iter->second;
        }

        template <typename SubMap, typename K, typename... Ks>
        CacheEntry* find_impl(SubMap& map, K const& key, Ks const&... ks)
        {
            auto iter = map.find(key);

            if(iter == map.end())
                return nullptr;

            return find_impl(iter->second, ks...);
        }

        void evictIfFull()
        {
            while(m_lru.size() >= m_maxEntries)
            {
                auto eraseFn = std::move(m_lru.back());
                m_lru.pop_back();
                eraseFn();
            }
        }

        template <typename SubMap, typename K>
        EvictFn add_new_impl(SubMap& map, Value const& value, K const& key)
        {
            m_lru.emplace_front();
            auto lruIter = m_lru.begin();
            auto iter    = map.emplace(key, CacheEntry{value, lruIter}).first;
            // Store a pointer to the key rather than the iterator: rehashing
            // invalidates unordered_map iterators, whereas pointers/references
            // to elements stay valid. find() completes before erase() destroys
            // the node, avoiding key-aliasing issues.
            return [&map, k = &iter->first]() { map.erase(map.find(*k)); };
        }

        template <typename SubMap, typename K, typename... Ks>
        EvictFn add_new_impl(SubMap& map, Value const& value, K const& key, Ks const&... ks)
        {
            auto iter       = map.try_emplace(key).first;
            auto childErase = add_new_impl(iter->second, value, ks...);
            return [&map, node = &*iter, childErase = std::move(childErase)]() {
                childErase();
                if(node->second.empty())
                    map.erase(map.find(node->first));
            };
        }

        Map                             m_map;
        LruList                         m_lru;
        mutable std::shared_timed_mutex m_mutex;
        Value                           m_nullValue;
        size_t                          m_maxEntries;

        bool                 m_lookupEfficiency;
        std::atomic<int64_t> m_lookups;
        std::atomic<int64_t> m_hits;
    };

    template <typename MyProblem, typename MySolution = typename MyProblem::Solution>
    class CachingLibrary : public SolutionLibrary<MyProblem, MySolution>
    {
    public:
        using Library = SolutionLibrary<MyProblem, MySolution>;
        using Cache  = CacheMap<std::tuple<std::shared_ptr<MySolution>, double>, AMDGPU, MyProblem>;

        // The solutions found for a problem and whether they are all of the
        // solutions the sub-library has: true when it returned fewer than were
        // asked for. Both come from one call and are published and read as one
        // CacheMap value.
        struct TopSolutionsEntry
        {
            SolutionVector<MySolution> solutions;
            bool                       alreadyRetAll = false;

            bool operator==(TopSolutionsEntry const& other) const
            {
                return alreadyRetAll == other.alreadyRetAll && solutions == other.solutions;
            }
            bool operator!=(TopSolutionsEntry const& other) const
            {
                return !(*this == other);
            }
        };

        using Caches            = CacheMap<TopSolutionsEntry, AMDGPU, MyProblem>;
        using CachesGroupedGemm = CacheMap<TopSolutionsEntry, AMDGPU, std::vector<MyProblem>>;

        CachingLibrary(std::shared_ptr<Library> subLibrary,
                       size_t                   maxCacheEntries = defaultMaxCacheEntries())
            : m_subLibrary(subLibrary)
            , m_cache(std::make_tuple(nullptr, std::numeric_limits<double>::max()), maxCacheEntries)
            , m_caches(TopSolutionsEntry{}, maxCacheEntries)
            , m_cachesGroupedGemm(TopSolutionsEntry{}, maxCacheEntries)
        {
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(MyProblem const& problem,
                                                               Hardware const&  hardware,
                                                               const int index) const override
        {
            return m_subLibrary->getSolutionByIndex(problem, hardware, index);
        }

        virtual std::shared_ptr<MySolution> findBestSolution(MyProblem const& problem,
                                                             Hardware const&  hardware,
                                                             double*          fitness
                                                             = nullptr) const override
        {
            try
            {
                double cachedFitness = std::numeric_limits<double>::max();
                fitness              = (fitness) ? fitness : &cachedFitness;

                auto const&                 amdgpu = dynamic_cast<AMDGPU const&>(hardware);
                std::shared_ptr<MySolution> solution;
                std::tie(solution, *fitness) = m_cache.find(problem, amdgpu);

                if(solution)
                    return solution;

                solution = m_subLibrary->findBestSolution(problem, hardware, fitness);
                if(solution)
                    m_cache.add(std::make_tuple(solution, *fitness), problem, amdgpu);

                return solution;
            }
            catch(std::bad_cast const& exc)
            {
                return m_subLibrary->findBestSolution(problem, hardware, fitness);
            }
        }

        virtual SolutionSet<MySolution>
            findAllSolutions(MyProblem const&          problem,
                             Hardware const&           hardware,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            return m_subLibrary->findAllSolutions(problem, hardware, searchType);
        }

        virtual SolutionSet<MySolution>
            findAllSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        SolutionLibrarySearchType     searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            return m_subLibrary->findAllSolutionsGroupedGemm(problems, hardware, searchType);
        }

        std::shared_ptr<MySolution> findSolutionInCache(MyProblem const& problem,
                                                        Hardware const&  hardware) const
        {
            auto const& amdgpu = dynamic_cast<AMDGPU const&>(hardware);

            return std::get<std::shared_ptr<MySolution>>(m_cache.find(problem, amdgpu));
        }

        virtual std::string type() const override
        {
            return "Caching Library";
        }
        virtual std::string description() const override
        {
            return "Caching Library";
        }

        std::shared_ptr<Library> library() const
        {
            return m_subLibrary;
        }

        virtual SolutionVector<MySolution> findTopSolutions(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            int numSolutions) const override
        {
            try
            {
                auto const& amdgpu = dynamic_cast<AMDGPU const&>(hardware);

                // One lookup returns the solutions and their already-returned-all bit together.
                auto cached = m_caches.find(problem, amdgpu);
                if(cached.solutions.size() >= numSolutions || cached.alreadyRetAll)
                    return std::move(cached.solutions);

                auto solutions = m_subLibrary->findTopSolutions(problem, hardware, numSolutions);
                if(solutions.size() != 0)
                {
                    const bool alreadyRetAll = solutions.size() < numSolutions;
                    m_caches.addIfPreferred(TopSolutionsEntry{solutions, alreadyRetAll},
                                            preferIncoming,
                                            problem,
                                            amdgpu);
                }

                return solutions;
            }
            catch(std::bad_cast const& exc)
            {
                return m_subLibrary->findTopSolutions(problem, hardware, numSolutions);
            }
            // TODO- redundant ??
            return m_subLibrary->findTopSolutions(problem, hardware, numSolutions);
        }

        virtual SolutionVector<MySolution>
            findTopSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        int                           numSolutions) const override
        {
            try
            {
                auto const& amdgpu = dynamic_cast<AMDGPU const&>(hardware);

                // As for a single GEMM: a cached list shorter than the request is
                // served only if the sub-library had no more to give.
                auto cached = m_cachesGroupedGemm.find(problems, amdgpu);
                if(!cached.solutions.empty()
                   && (cached.solutions.size() >= static_cast<size_t>(numSolutions)
                       || cached.alreadyRetAll))
                    return std::move(cached.solutions);

                auto solutions
                    = m_subLibrary->findTopSolutionsGroupedGemm(problems, hardware, numSolutions);
                if(solutions.size() != 0)
                {
                    const bool alreadyRetAll = solutions.size() < static_cast<size_t>(numSolutions);
                    m_cachesGroupedGemm.addIfPreferred(TopSolutionsEntry{solutions, alreadyRetAll},
                                                       preferIncoming,
                                                       problems,
                                                       amdgpu);
                }

                return solutions;
            }
            catch(std::bad_cast const& exc)
            {
                return m_subLibrary->findTopSolutionsGroupedGemm(problems, hardware, numSolutions);
            }
            return m_subLibrary->findTopSolutionsGroupedGemm(problems, hardware, numSolutions);
        }

    private:
        // A shorter list must not replace a longer one for these problems. For
        // equal-length lists, keep the incoming one only if it upgrades
        // alreadyRetAll from false to true to avoid repeated top-up rescans.
        static bool preferIncoming(TopSolutionsEntry const& existing,
                                   TopSolutionsEntry const& incoming)
        {
            return incoming.solutions.size() > existing.solutions.size()
                   || (incoming.solutions.size() == existing.solutions.size()
                       && incoming.alreadyRetAll && !existing.alreadyRetAll);
        }

        std::shared_ptr<Library>  m_subLibrary;
        mutable Cache             m_cache;
        mutable Caches            m_caches;
        mutable CachesGroupedGemm m_cachesGroupedGemm;
    };

} // namespace TensileLite
