/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hiptensor/hiptensor_types.h>

namespace hiptensor
{
    template <typename T>
    auto findSolutionByUid(const std::vector<T*>& candidates, std::size_t Uid)
    {
        T* solPtr = nullptr;
        for(auto sol : candidates)
        {
            if(sol->uid() == Uid)
            {
                solPtr = sol;
                break;
            }
        }
        return solPtr;
    }

    //Updatable priority queue
    template <typename T, typename PriorityType, typename Compare = std::less<PriorityType>>
    class UpdatablePriorityQueue
    {
    public:
        //An element in the queue
        struct Element
        {
            T            key;
            PriorityType priority;
            std::size_t  heapIndex;
        };

        // The queue owns its elements, and mKeyToElement points into them, so it can be moved
        // but not copied. Use sorted() to read the elements without changing the queue.
        UpdatablePriorityQueue()                                         = default;
        UpdatablePriorityQueue(const UpdatablePriorityQueue&)            = delete;
        UpdatablePriorityQueue& operator=(const UpdatablePriorityQueue&) = delete;
        UpdatablePriorityQueue(UpdatablePriorityQueue&&)                 = default;
        UpdatablePriorityQueue& operator=(UpdatablePriorityQueue&&)      = default;

        //Insert a new element
        void push(const T& key, const PriorityType& priority)
        {
            mHeapData.push_back(
                std::make_unique<Element>(Element{key, priority, mHeapData.size()}));
            mKeyToElement[key] = mHeapData.back().get();
            siftUp(mHeapData.size() - 1);
        }

        //Update the priority of an existing element
        bool updateItem(const T& key, const PriorityType& new_priority)
        {
            bool retVal = false;
            auto it     = mKeyToElement.find(key);
            if(it != mKeyToElement.end())
            {
                Element*     elem         = it->second;
                PriorityType old_priority = elem->priority;
                elem->priority            = new_priority;

                if(compare(new_priority, old_priority))
                {
                    siftUp(elem->heapIndex);
                }
                else
                {
                    siftDown(elem->heapIndex);
                }

                retVal = true;
            }

            return retVal;
        }

        const T& topKey() const
        {
            return mHeapData[0]->key;
        }

        const std::pair<T, PriorityType> top() const
        {
            return {mHeapData[0]->key, mHeapData[0]->priority};
        }

        //Remove the top element
        void pop()
        {
            if(empty())
                return;
            mKeyToElement.erase(mHeapData[0]->key);
            std::swap(mHeapData[0], mHeapData.back());
            mHeapData[0]->heapIndex = 0;
            mHeapData.pop_back();
            if(!empty())
            {
                siftDown(0);
            }
        }

        bool empty() const
        {
            return mHeapData.empty();
        }

        std::size_t size() const
        {
            return mHeapData.size();
        }

        //All elements as (key, priority) pairs, in the order pop() would remove them
        std::vector<std::pair<T, PriorityType>> sorted() const
        {
            std::vector<std::pair<T, PriorityType>> items;
            items.reserve(mHeapData.size());
            for(auto const& elem : mHeapData)
            {
                items.emplace_back(elem->key, elem->priority);
            }
            std::sort(items.begin(), items.end(), [this](auto const& a, auto const& b) {
                return compare(a.second, b.second);
            });
            return items;
        }

    private:
        std::vector<std::unique_ptr<Element>> mHeapData;
        std::unordered_map<T, Element*>       mKeyToElement;
        Compare                               compare;

        void siftUp(std::size_t index)
        {
            if(index < 1)
                return;

            std::size_t parent_index = (index - 1) / 2;
            if(compare(mHeapData[index]->priority, mHeapData[parent_index]->priority))
            {
                std::swap(mHeapData[index], mHeapData[parent_index]);
                mHeapData[index]->heapIndex        = index;
                mHeapData[parent_index]->heapIndex = parent_index;
                siftUp(parent_index);
            }
        }

        void siftDown(std::size_t index)
        {
            std::size_t left_child  = 2 * index + 1;
            std::size_t right_child = 2 * index + 2;
            std::size_t largest     = index;

            if(left_child < mHeapData.size()
               && compare(mHeapData[left_child]->priority, mHeapData[largest]->priority))
                largest = left_child;
            if(right_child < mHeapData.size()
               && compare(mHeapData[right_child]->priority, mHeapData[largest]->priority))
                largest = right_child;

            if(largest != index)
            {
                std::swap(mHeapData[largest], mHeapData[index]);
                mHeapData[largest]->heapIndex = largest;
                mHeapData[index]->heapIndex   = index;
                siftDown(largest);
            }
        }
    };

    class PlanCache
    {
    public:
        using HashId   = std::size_t;
        using Uid      = std::size_t;
        using UseStamp = uint64_t;

        //The plan cache of a device with the architecture deviceArch and cuCount compute units.
        //Plan cache files record them, and only files of the same device are read back.
        PlanCache(std::string deviceArch, uint32_t cuCount);
        ~PlanCache() = default;

        //Get hash ID from operation descriptor pointer, for the solutions of a backend
        //The key takes the backend and every field of the problem that selects a kernel
        HashId getHashID(hiptensorOperationDescriptor_t desc, std::string const& backend);

        //Query solution Uid of a backend through operation descriptor pointer
        Uid querySolutionUid(hiptensorOperationDescriptor_t desc, std::string const& backend);

        //Add a cache record to the solution table
        //If the table size exceeds the maximum size, then remove one LRU(least-recently-used) record
        void addCacheLine(HashId hashId, Uid sol_id);

        //Function for serialization to disk
        hiptensorStatus_t writeFile(const char fileName[]);

        //Function for deserialization from disk. A file that is not a plan cache file, such as
        //one of earlier versions without a header, is refused with HIPTENSOR_STATUS_INVALID_VALUE,
        //a file of another format version, platform or device with HIPTENSOR_STATUS_NOT_SUPPORTED,
        //and a damaged file (such as one truncated or with data after its last line) with
        //HIPTENSOR_STATUS_IO_ERROR. The cache is left unchanged then.
        //On success, numCachelinesRead is the number of lines read.
        hiptensorStatus_t readFile(const char fileName[], uint32_t& numCachelinesRead);

        uint32_t getCachelinesNum()
        {
            return mPlanCacheLines.size();
        }

        //Resize Plan Cache
        void resize(uint32_t numEntries);

    private:
        //Architecture name and compute unit count of the device
        std::string const mDeviceArch;
        uint32_t const    mCuCount;

        //Max size of the hash table
        uint32_t mMaxCachelines;

        //Hash table to store solution uid for lookup by hash key
        std::unordered_map<HashId, Uid> mPlanCacheLines;

        //Heap to sort the solution uid by use, the least recently used on top
        UpdatablePriorityQueue<HashId, UseStamp> mPqUidUsedTimes;

        //Stamp of the next use of a cache line, increasing with every use
        UseStamp mNextUseStamp;

        //Mutex to implement the plan cache in a thread-safe manner
        mutable std::mutex mMutex;

        //Mutex that serializes writing and reading plan cache files, held during the file I/O
        //without holding mMutex
        std::mutex mFileMutex;

        //Get solution id through hash key
        Uid getSolutionID(HashId hashId);

        //Update cache line used time
        void updateCachelineTime(HashId hashId);
    };

} // namespace hiptensor
