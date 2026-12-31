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

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <system_error>

#ifndef _WIN32
#include <unistd.h>
#endif

#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>

#include "rtc.hpp"

namespace hiptensor
{
    namespace kpack
    {
        namespace
        {
            namespace fs = std::filesystem;

            // Files that stand in for system headers the sources reach through
            // hiptensor_types.h: hipRTC provides their contents itself.
            struct Stub
            {
                char const* name;
                char const* text;
            };
            constexpr Stub kStubs[] = {
                {"stdint.h", "// hipRTC declares the fixed-width integer types itself\n"},
                {"hip/hip_common.h", "// hipRTC's runtime header provides the HIP macros\n"},
            };

            // A new private directory under the temporary directory.
            bool makePrivateDirectory(fs::path& dir, std::string& reason)
            {
                std::error_code ec;
                fs::path const  base = fs::temp_directory_path(ec);
                if(ec)
                {
                    reason = "no temporary directory";
                    return false;
                }
#ifdef _WIN32
                for(int i = 0; i < 100; i++)
                {
                    dir = base / ("hiptensor-rtc-" + std::to_string(std::rand()));
                    if(fs::create_directory(dir, ec))
                    {
                        return true;
                    }
                }
                reason = "cannot create a directory under " + base.string();
                return false;
#else
                std::string pattern = (base / "hiptensor-rtc-XXXXXX").string();
                if(mkdtemp(pattern.data()) == nullptr) // mode 0700
                {
                    reason = "cannot create a directory under " + base.string();
                    return false;
                }
                dir = pattern;
                return true;
#endif
            }

            bool writeTree(fs::path const&             dir,
                           std::vector<RtcFile> const& files,
                           std::string&                reason)
            {
                auto put = [&](std::string const& name, void const* data, size_t size) {
                    fs::path const  path = dir / name;
                    std::error_code ec;
                    fs::create_directories(path.parent_path(), ec);
                    std::ofstream out(path, std::ios::binary | std::ios::trunc);
                    out.write(static_cast<char const*>(data), static_cast<std::streamsize>(size));
                    if(!out)
                    {
                        reason = "cannot write " + path.string();
                        return false;
                    }
                    return true;
                };
                for(auto const& stub : kStubs)
                {
                    if(!put(stub.name, stub.text, std::char_traits<char>::length(stub.text)))
                    {
                        return false;
                    }
                }
                for(auto const& f : files)
                {
                    if(!put(f.name, f.data, f.size))
                    {
                        return false;
                    }
                }
                return true;
            }

            struct Trees
            {
                std::mutex                      mutex;
                std::map<std::string, fs::path> byId;
                ~Trees()
                {
                    for(auto const& [id, dir] : byId)
                    {
                        std::error_code ec;
                        fs::remove_all(dir, ec);
                    }
                }
            };

            // The directory of a set of headers, written on first use.
            bool treeOf(std::vector<RtcFile> const& files,
                        std::string const&          id,
                        fs::path&                   dir,
                        std::string&                reason)
            {
                static Trees     trees;
                std::scoped_lock lock(trees.mutex);
                auto             found = trees.byId.find(id);
                if(found != trees.byId.end())
                {
                    dir = found->second;
                    return true;
                }
                if(!makePrivateDirectory(dir, reason) || !writeTree(dir, files, reason))
                {
                    return false;
                }
                trees.byId.emplace(id, dir);
                return true;
            }
        } // namespace

        RtcInfo const& rtcInfo()
        {
            static RtcInfo const info = [] {
                RtcInfo i;
                int     major = 0, minor = 0;
                if(hiprtcVersion(&major, &minor) != HIPRTC_SUCCESS)
                {
                    i.reason = "hipRTC is not available";
                    return i;
                }
                int runtime = 0;
                static_cast<void>(hipRuntimeGetVersion(&runtime));
                i.available  = true;
                i.compilerId = "hiprtc-" + std::to_string(major) + "." + std::to_string(minor)
                               + ";hip-" + std::to_string(runtime);
                return i;
            }();
            return info;
        }

        bool rtcCompile(std::string const&              source,
                        std::string const&              isa,
                        std::vector<RtcFile> const&     files,
                        std::string const&              filesId,
                        std::vector<std::string> const& options,
                        std::vector<uint8_t>&           code,
                        std::string&                    log)
        {
            if(!rtcInfo().available)
            {
                log = rtcInfo().reason;
                return false;
            }
            fs::path dir;
            if(!treeOf(files, filesId, dir, log))
            {
                return false;
            }
            hiprtcProgram program = nullptr;
            if(hiprtcCreateProgram(&program, source.c_str(), "kernel.hip", 0, nullptr, nullptr)
               != HIPRTC_SUCCESS)
            {
                log = "hiprtcCreateProgram failed";
                return false;
            }
            std::vector<std::string> all = {"--offload-arch=" + isa,
                                            "-O3",
                                            "-std=c++20",
                                            "-fno-offload-uniform-block",
                                            "-I" + dir.string()};
            all.insert(all.end(), options.begin(), options.end());
            std::vector<char const*> argv;
            for(auto const& o : all)
            {
                argv.push_back(o.c_str());
            }
            auto const status
                = hiprtcCompileProgram(program, static_cast<int>(argv.size()), argv.data());
            size_t logSize = 0;
            if(hiprtcGetProgramLogSize(program, &logSize) == HIPRTC_SUCCESS && logSize > 1)
            {
                log.assign(logSize, '\0');
                static_cast<void>(hiprtcGetProgramLog(program, log.data()));
                log.resize(log.find('\0') == std::string::npos ? log.size() : log.find('\0'));
            }
            bool ok = status == HIPRTC_SUCCESS;
            if(ok)
            {
                size_t size = 0;
                ok          = hiprtcGetCodeSize(program, &size) == HIPRTC_SUCCESS && size > 0;
                if(ok)
                {
                    code.resize(size);
                    ok = hiprtcGetCode(program, reinterpret_cast<char*>(code.data()))
                         == HIPRTC_SUCCESS;
                }
            }
            if(!ok && log.empty())
            {
                log = hiprtcGetErrorString(status);
            }
            static_cast<void>(hiprtcDestroyProgram(&program));
            return ok;
        }
    } // namespace kpack
} // namespace hiptensor
