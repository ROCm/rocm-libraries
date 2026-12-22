/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

// Reads and writes plan cache files in the layout hiptensorHandleWritePlanCacheToFile writes,
// so tests can inspect the lines of a plan cache and craft files for
// hiptensorHandleReadPlanCacheFromFile.

#ifndef HIPTENSOR_TEST_PLAN_CACHE_FILE_HPP
#define HIPTENSOR_TEST_PLAN_CACHE_FILE_HPP

#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace hiptensor_test
{
    // The contents of a plan cache file: the magic "HTPC", the format version, the platform, the
    // device architecture and compute unit count, the maximum number of cache lines, and the
    // (hash key, solution uid) lines, least recently used first. In the file every integer is
    // little-endian and every string is a u32 length followed by its bytes.
    struct PlanCacheFile
    {
        std::string                                magic   = "HTPC";
        uint32_t                                   version = 1u;
        std::string                                platform;
        std::string                                deviceArch;
        uint32_t                                   cuCount       = 0u;
        uint32_t                                   maxCachelines = 0u;
        std::vector<std::pair<uint64_t, uint64_t>> lines;
    };

    namespace detail
    {
        inline void putLittleEndian(std::string& out, uint64_t value, int count)
        {
            for(int i = 0; i < count; i++)
            {
                out.push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
            }
        }

        inline bool getLittleEndian(std::istream& in, uint64_t& value, int count)
        {
            unsigned char data[8];
            if(!in.read(reinterpret_cast<char*>(data), count))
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

        // Strings longer than this are taken as a damaged file.
        constexpr uint64_t maxStringLength = 256u;

        inline bool getString(std::istream& in, std::string& value)
        {
            uint64_t length = 0;
            if(!getLittleEndian(in, length, 4) || length > maxStringLength)
            {
                return false;
            }
            value.assign(length, '\0');
            return static_cast<bool>(in.read(value.data(), static_cast<std::streamsize>(length)));
        }
    } // namespace detail

    // Writes `file` to `path`. Returns false if the file cannot be written.
    inline bool writePlanCacheFile(std::string const& path, PlanCacheFile const& file)
    {
        using detail::putLittleEndian;

        std::string bytes = file.magic;
        putLittleEndian(bytes, file.version, 4);
        putLittleEndian(bytes, file.platform.size(), 4);
        bytes += file.platform;
        putLittleEndian(bytes, file.deviceArch.size(), 4);
        bytes += file.deviceArch;
        putLittleEndian(bytes, file.cuCount, 4);
        putLittleEndian(bytes, file.maxCachelines, 4);
        putLittleEndian(bytes, file.lines.size(), 8);
        for(auto const& [hash, uid] : file.lines)
        {
            putLittleEndian(bytes, hash, 8);
            putLittleEndian(bytes, uid, 8);
        }

        std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return out.good();
    }

    // Reads the plan cache file at `path` into `file`. Returns false, leaving `file` unchanged,
    // if the file cannot be read, does not start with the magic, is truncated, or has bytes
    // after the lines.
    inline bool readPlanCacheFile(std::string const& path, PlanCacheFile& file)
    {
        using detail::getLittleEndian;
        using detail::getString;

        std::ifstream in(path, std::ios::in | std::ios::binary);
        PlanCacheFile result;
        result.magic.assign(4, '\0');
        if(!in.read(result.magic.data(), 4) || result.magic != "HTPC")
        {
            return false;
        }

        uint64_t version = 0, cuCount = 0, maxCachelines = 0, numLines = 0;
        if(!getLittleEndian(in, version, 4) || !getString(in, result.platform)
           || !getString(in, result.deviceArch) || !getLittleEndian(in, cuCount, 4)
           || !getLittleEndian(in, maxCachelines, 4) || !getLittleEndian(in, numLines, 8)
           || numLines > maxCachelines)
        {
            return false;
        }
        result.version       = static_cast<uint32_t>(version);
        result.cuCount       = static_cast<uint32_t>(cuCount);
        result.maxCachelines = static_cast<uint32_t>(maxCachelines);

        result.lines.resize(numLines);
        for(auto& [hash, uid] : result.lines)
        {
            if(!getLittleEndian(in, hash, 8) || !getLittleEndian(in, uid, 8))
            {
                return false;
            }
        }
        // peek() also returns eof after a read error, which leaves eofbit clear and sets badbit.
        if(in.peek() != std::ifstream::traits_type::eof() || !in.eof() || in.bad())
        {
            return false;
        }

        file = std::move(result);
        return true;
    }
} // namespace hiptensor_test

#endif // HIPTENSOR_TEST_PLAN_CACHE_FILE_HPP
