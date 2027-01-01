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

#include <algorithm>
#include <cassert>
#include <fstream>
#include <iterator>

#include "backends/common/backend.hpp"
#include "data_types.hpp"
#include "hash.hpp"
#include "plan_cache.hpp"
#include "plan_cache_key.hpp"
#include "util.hpp"

namespace hiptensor
{
    namespace
    {
        // Plan cache file layout, with every integer little-endian:
        //   char[4] magic "HTPC", u32 format version,
        //   u32 length and the bytes of the platform name,
        //   u32 length and the bytes of the device architecture name, u32 compute unit count,
        //   u32 maximum number of cache lines, u64 line count,
        //   then per line the u64 hash key and the u64 solution uid, least recently used first.
        // Hash keys and solution uids hash integers and strings with std::hash, whose values
        // differ between C++ standard libraries, and the best kernel depends on the device, so a
        // file of another platform or device is refused.
        constexpr char     planCacheMagic[4]      = {'H', 'T', 'P', 'C'};
        constexpr uint32_t planCacheFormatVersion = 1u;

        // A longer name is taken as a damaged file.
        constexpr uint32_t maxNameLength = 256u;

        // The operating system and the C++ standard library the library is built with.
        constexpr char planCachePlatform[] =
#if defined(_WIN32)
            "windows"
#elif defined(__linux__)
            "linux"
#else
            "unknown"
#endif
#if defined(_LIBCPP_VERSION)
            "-libc++";
#elif defined(__GLIBCXX__)
            "-libstdc++";
#elif defined(_CPPLIB_VER)
            "-msvc";
#else
            "-unknown";
#endif

        // The architecture name without its target features (such as ":sramecc+:xnack-").
        std::string baseArchName(std::string const& archName)
        {
            return archName.substr(0, archName.find(':'));
        }

        void putLittleEndian(std::string& out, uint64_t value, int count)
        {
            for(int i = 0; i < count; i++)
            {
                out.push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
            }
        }

        void putString(std::string& out, std::string const& value)
        {
            putLittleEndian(out, value.size(), 4);
            out.append(value);
        }

        class PlanCacheFileReader
        {
        public:
            explicit PlanCacheFileReader(std::istream& stream)
                : mStream(stream)
            {
            }

            bool bytes(char* data, std::size_t count)
            {
                return static_cast<bool>(mStream.read(data, static_cast<std::streamsize>(count)));
            }

            bool u32(uint32_t& value)
            {
                uint64_t result = 0;
                if(!littleEndian(result, 4))
                {
                    return false;
                }
                value = static_cast<uint32_t>(result);
                return true;
            }

            bool u64(uint64_t& value)
            {
                return littleEndian(value, 8);
            }

            //Whether the whole file was read. peek() also returns eof after a read error, which
            //leaves eofbit clear and sets badbit.
            bool atEnd()
            {
                return mStream.peek() == std::char_traits<char>::eof() && mStream.eof()
                       && !mStream.bad();
            }

            bool str(std::string& value)
            {
                uint32_t length = 0;
                if(!u32(length) || length > maxNameLength)
                {
                    return false;
                }
                value.assign(length, '\0');
                return bytes(value.data(), length);
            }

        private:
            bool littleEndian(uint64_t& value, int count)
            {
                unsigned char data[8];
                if(!bytes(reinterpret_cast<char*>(data), count))
                {
                    return false;
                }
                value = 0;
                for(int i = 0; i < count; i++)
                {
                    value |= static_cast<uint64_t>(data[i]) << (8 * i);
                }
                return true;
            }

            std::istream& mStream;
        };
    } // namespace

    /////// Class PlanCache ////////////////////////

    PlanCache::PlanCache(std::string deviceArch, uint32_t cuCount)
        : mDeviceArch(baseArchName(deviceArch))
        , mCuCount(cuCount)
        , mMaxCachelines(128)
        , mNextUseStamp(0)
    {
    }

    PlanCache::HashId PlanCache::getHashID(hiptensorOperationDescriptor_t desc,
                                           std::string const&             backendName)
    {
        return planCacheKey(desc, backendName);
    }

    PlanCache::Uid PlanCache::querySolutionUid(hiptensorOperationDescriptor_t desc,
                                               std::string const&             backend)
    {
        std::scoped_lock lock(mMutex);

        PlanCache::HashId hashID      = getHashID(desc, backend);
        PlanCache::Uid    solutionUid = getSolutionID(hashID);
        //Update cache line used time
        if(solutionUid > 0ull)
            updateCachelineTime(hashID);

        return solutionUid;
    }

    void PlanCache::addCacheLine(HashId hashId, Uid sol_id)
    {
        std::scoped_lock lock(mMutex);

        assert(mMaxCachelines > 0);

        //If a new cache line would exceed the maximum size, then remove the LRU(least-recently-used) record.
        //An existing cache line is updated in place and needs no room.
        if(!mPlanCacheLines.contains(hashId))
        {
            while(mPlanCacheLines.size() >= mMaxCachelines && !mPqUidUsedTimes.empty())
            {
                std::pair<HashId, UseStamp> lru_item = mPqUidUsedTimes.top();
                mPqUidUsedTimes.pop();

                mPlanCacheLines.erase(lru_item.first);
            }
        }

        //Add the cache line
        mPlanCacheLines[hashId] = sol_id;

        //Also add the cache line generation time to a min heap
        updateCachelineTime(hashId);
    }

    void PlanCache::updateCachelineTime(HashId hashId)
    {
        UseStamp stamp = mNextUseStamp++;
        if(!mPqUidUsedTimes.updateItem(hashId, stamp))
            mPqUidUsedTimes.push(hashId, stamp);

        assert(mPqUidUsedTimes.size() == mPlanCacheLines.size());
    }

    void PlanCache::resize(uint32_t numEntries)
    {
        std::scoped_lock lock(mMutex);

        if(numEntries < 1u)
            return;

        mMaxCachelines = numEntries;

        //If the table size exceeds the maximum size, then remove extra LRU(least-recently-used) records
        while(mPqUidUsedTimes.size() > mMaxCachelines)
        {
            std::pair<HashId, UseStamp> lru_item = mPqUidUsedTimes.top();
            mPqUidUsedTimes.pop();

            mPlanCacheLines.erase(lru_item.first);
        }
    }

    PlanCache::Uid PlanCache::getSolutionID(HashId hashId)
    {
        if(mPlanCacheLines.find(hashId) != mPlanCacheLines.end())
            return mPlanCacheLines[hashId];
        return 0ull;
    }

    hiptensorStatus_t PlanCache::writeFile(const char fileName[])
    {
        std::scoped_lock fileLock(mFileMutex);

        std::string buffer;
        {
            std::scoped_lock lock(mMutex);

            buffer.append(planCacheMagic, sizeof(planCacheMagic));
            putLittleEndian(buffer, planCacheFormatVersion, 4);
            putString(buffer, planCachePlatform);
            putString(buffer, mDeviceArch);
            putLittleEndian(buffer, mCuCount, 4);
            putLittleEndian(buffer, mMaxCachelines, 4);

            auto usedTimes = mPqUidUsedTimes.sorted();
            putLittleEndian(buffer, usedTimes.size(), 8);
            for(auto const& line : usedTimes)
            {
                putLittleEndian(buffer, line.first, 8);
                putLittleEndian(buffer, mPlanCacheLines.at(line.first), 8);
            }
        }

        std::ofstream fstream(fileName, std::ios::out | std::ios::binary | std::ios::trunc);
        if(!fstream.is_open())
        {
            return HIPTENSOR_STATUS_IO_ERROR;
        }

        fstream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        fstream.close();

        return fstream.fail() ? HIPTENSOR_STATUS_IO_ERROR : HIPTENSOR_STATUS_SUCCESS;
    }

    hiptensorStatus_t PlanCache::readFile(const char fileName[], uint32_t& numCachelinesRead)
    {
        std::scoped_lock fileLock(mFileMutex);

        std::ifstream fstream(fileName, std::ios::in | std::ios::binary);
        if(!fstream.is_open())
        {
            return HIPTENSOR_STATUS_IO_ERROR;
        }

        PlanCacheFileReader reader(fstream);

        //Files without the header, such as those of earlier versions, are not plan cache files.
        //A read error, such as reading a directory, is not a file without the header.
        char magic[sizeof(planCacheMagic)];
        if(!reader.bytes(magic, sizeof(magic)))
        {
            return fstream.bad() ? HIPTENSOR_STATUS_IO_ERROR : HIPTENSOR_STATUS_INVALID_VALUE;
        }
        if(!std::equal(std::begin(magic), std::end(magic), std::begin(planCacheMagic)))
        {
            return HIPTENSOR_STATUS_INVALID_VALUE;
        }

        uint32_t formatVersion = 0;
        if(!reader.u32(formatVersion))
        {
            return HIPTENSOR_STATUS_IO_ERROR;
        }
        if(formatVersion != planCacheFormatVersion)
        {
            return HIPTENSOR_STATUS_NOT_SUPPORTED;
        }

        std::string platform, deviceArch;
        uint32_t    cuCount = 0;
        if(!reader.str(platform) || !reader.str(deviceArch) || !reader.u32(cuCount))
        {
            return HIPTENSOR_STATUS_IO_ERROR;
        }
        if(platform != planCachePlatform || deviceArch != mDeviceArch || cuCount != mCuCount)
        {
            return HIPTENSOR_STATUS_NOT_SUPPORTED;
        }

        uint32_t maxCachelines = 0;
        uint64_t numLines      = 0;
        if(!reader.u32(maxCachelines) || !reader.u64(numLines) || maxCachelines < 1u
           || numLines > maxCachelines)
        {
            return HIPTENSOR_STATUS_IO_ERROR;
        }

        //Read every line before changing the cache, so a damaged file leaves it unchanged
        std::unordered_map<HashId, Uid> planCacheLines;
        std::vector<HashId>             leastRecentlyUsedFirst;
        for(uint64_t num = 0; num < numLines; num++)
        {
            uint64_t hashId = 0, uId = 0;
            if(!reader.u64(hashId) || !reader.u64(uId)
               || !planCacheLines.emplace(static_cast<HashId>(hashId), static_cast<Uid>(uId))
                       .second)
            {
                return HIPTENSOR_STATUS_IO_ERROR;
            }
            leastRecentlyUsedFirst.push_back(static_cast<HashId>(hashId));
        }
        if(!reader.atEnd())
        {
            return HIPTENSOR_STATUS_IO_ERROR;
        }

        std::scoped_lock lock(mMutex);

        UpdatablePriorityQueue<HashId, UseStamp> usedTimes;
        for(auto hashId : leastRecentlyUsedFirst)
        {
            usedTimes.push(hashId, mNextUseStamp++);
        }

        mMaxCachelines  = maxCachelines;
        mPlanCacheLines = std::move(planCacheLines);
        mPqUidUsedTimes = std::move(usedTimes);

        numCachelinesRead = static_cast<uint32_t>(mPlanCacheLines.size());
        return HIPTENSOR_STATUS_SUCCESS;
    }

} // namespace hiptensor
