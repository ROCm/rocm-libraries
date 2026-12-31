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

#include <sstream>
#include <vector>

#include "../kpack/kernel_cache.hpp"
#include "../kpack/rtc.hpp"
#include "../kpack/sha256.hpp"
#include "data_types.hpp"
#include "ke_jit.hpp"
#include "platform.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace jit
        {
            // The device headers embedded in the library (generated: ke_jit_headers.cpp).
            struct EmbeddedFile
            {
                char const*          name;
                unsigned char const* data;
                size_t               size;
            };
            extern EmbeddedFile const kEmbeddedFiles[];
            extern size_t const       kEmbeddedFileCount;
        } // namespace jit

        namespace
        {
            // Bump when the code of a spec key can change (the rendering or its options).
            constexpr uint32_t kJitAbi      = 1;
            constexpr char     kKeyPrefix[] = "hiptensor-ke-jit/v1|";
            constexpr char     kEwKernel[]  = "hiptensor_ke_ew_jit";

            bool envOff(char const* name)
            {
                auto v = getEnvironmentVariable(name);
                return v && (*v == "0" || *v == "off");
            }

            bool envOn(char const* name)
            {
                auto v = getEnvironmentVariable(name);
                return v && !v->empty() && *v != "0";
            }

            kpack::KernelCache& cache()
            {
                static kpack::CacheOwner const owner{backend::kKeBackendName,
                                                     kJitAbi,
                                                     kKeyPrefix,
                                                     kpack::rtcInfo().compilerId,
                                                     "KE kernel cache"};
                return kpack::KernelCache::of(owner);
            }

            // The embedded headers, and an id of their contents (their directory per process).
            std::vector<kpack::RtcFile> const& headers(std::string& id)
            {
                static std::string                       sid;
                static std::vector<kpack::RtcFile> const files = [] {
                    std::vector<kpack::RtcFile> f;
                    kpack::digest::Sha256       sha;
                    for(size_t i = 0; i < jit::kEmbeddedFileCount; i++)
                    {
                        auto const& e = jit::kEmbeddedFiles[i];
                        f.push_back({e.name, e.data, e.size});
                        sha.update(e.name, std::char_traits<char>::length(e.name) + 1);
                        sha.update(e.data, e.size);
                    }
                    auto const d = sha.digest();
                    sid          = kpack::digest::hexOf(d.data(), d.size());
                    return f;
                }();
                id = sid;
                return files;
            }

            template <typename T, size_t N>
            std::string list(T const (&v)[N], int n)
            {
                std::ostringstream s;
                for(int i = 0; i < n; i++)
                {
                    s << (i ? "," : "") << v[i];
                }
                return s.str();
            }

            // Every value the specialized kernel's code depends on.
            std::string specKeyOf(EwPlan const& plan)
            {
                auto const&        a = plan.args;
                std::ostringstream k;
                k << kKeyPrefix << "ew|" << (plan.variant.f64 ? "f64" : "f32") << "|"
                  << (plan.variant.idx64 ? "i64" : "i32") << "|r" << a.rank << "|e"
                  << list(a.extent, a.rank);
                for(int i = 0; i < a.nin; i++)
                {
                    k << "|s" << i << ":" << list(a.stride[i], a.rank);
                }
                k << "|so:" << list(a.stride[kEwMaxInputs], a.rank) << "|n" << a.nin << "|t"
                  << list(a.inType, a.nin) << ">" << a.outType << "|u" << list(a.unaryOp, a.nin)
                  << "|b" << a.opAB << "," << a.opABC;
                return k.str();
            }

            template <typename T, size_t N>
            std::string array(T const (&v)[N])
            {
                std::ostringstream s;
                s << "{";
                for(size_t i = 0; i < N; i++)
                {
                    s << (i ? ", " : "") << v[i] << (sizeof(T) == 8 ? "LL" : "");
                }
                s << "}";
                return s.str();
            }

            std::string renderEw(EwPlan const& plan)
            {
                auto const&        a = plan.args;
                std::ostringstream s;
                s << "#include \"device/ke_ew_kernel.hpp\"\n"
                  << "namespace\n{\nstruct Spec\n{\n"
                  << "    static constexpr int kRank = " << a.rank << ";\n"
                  << "    static constexpr int64_t kExtent[" << kEwMaxDims
                  << "] = " << array(a.extent) << ";\n"
                  << "    static constexpr int64_t kStride[" << kEwMaxInputs + 1 << "]["
                  << kEwMaxDims << "] = {";
                for(int i = 0; i <= kEwMaxInputs; i++)
                {
                    s << (i ? ", " : "") << array(a.stride[i]);
                }
                s << "};\n"
                  << "    static constexpr int kNin = " << a.nin << ";\n"
                  << "    static constexpr int32_t kInType[" << kEwMaxInputs
                  << "] = " << array(a.inType) << ";\n"
                  << "    static constexpr int32_t kOutType = " << a.outType << ";\n"
                  << "    static constexpr int32_t kUnaryOp[" << kEwMaxInputs
                  << "] = " << array(a.unaryOp) << ";\n"
                  << "    static constexpr int32_t kOpAB = " << a.opAB << ";\n"
                  << "    static constexpr int32_t kOpABC = " << a.opABC << ";\n"
                  << "};\n} // namespace\n"
                  << "extern \"C\" __global__ __launch_bounds__(" << kEwBlock << ") void "
                  << kEwKernel << "(hiptensor::ke::EwArgs args)\n{\n"
                  << "    hiptensor::ke::ewBody<" << (plan.variant.f64 ? "double" : "float") << ", "
                  << (plan.variant.idx64 ? "true" : "false")
                  << ", hiptensor::ke::EwFixed<Spec>>(args);\n}\n";
                return s.str();
            }
        } // namespace

        bool jitRequested(hiptensorPlanPreference const* pref)
        {
            return pref != nullptr && pref->mJit == HIPTENSOR_JIT_MODE_DEFAULT
                   && !envOff("HIPTENSOR_KE_JIT");
        }

        bool jitElementwise(EwPlan const&             plan,
                            backend::DeviceKey const& device,
                            JitKernel&                out,
                            std::string&              reason)
        {
            if(plan.tiled || plan.args.n == 0)
            {
                reason = "not a generic elementwise launch";
                return false;
            }
            if(!kpack::rtcInfo().available)
            {
                reason = kpack::rtcInfo().reason;
                return false;
            }
            out                     = JitKernel{};
            out.specKey             = specKeyOf(plan);
            bool const      compile = !envOn("HIPTENSOR_KE_JIT_NO_COMPILE");
            kpack::Obtained got;
            auto const      build = [&](kpack::CacheEntry& entry, std::string& why) {
                std::string id;
                auto const& files = headers(id);
                entry.kernelName  = kEwKernel;
                return kpack::rtcCompile(
                    renderEw(plan), device.archName, files, id, {}, entry.code, why);
            };
            if(!cache().obtain(out.specKey, device.archName, compile, build, got, reason))
            {
                return false;
            }
            out.function = got.entry->function(reason);
            if(out.function == nullptr)
            {
                return false;
            }
            out.how       = got.compiled  ? "compiled"
                            : got.dirHit  ? "directory"
                            : got.fileHit ? "file"
                                          : "memory";
            out.compileMs = got.compileMs;
            return true;
        }

        hipError_t launchJitElementwise(hipFunction_t function,
                                        EwArgs const& args,
                                        uint32_t      grid,
                                        hipStream_t   stream)
        {
            EwArgs copy     = args;
            size_t size     = sizeof(copy);
            void*  config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                               &copy,
                               HIP_LAUNCH_PARAM_BUFFER_SIZE,
                               &size,
                               HIP_LAUNCH_PARAM_END};
            return hipModuleLaunchKernel(
                function, grid, 1, 1, kEwBlock, 1, 1, 0, stream, nullptr, config);
        }

        hiptensorStatus_t writeJitCache(backend::DeviceKey const& device, char const* fileName)
        {
            return cache().write(fileName, device.archName);
        }

        hiptensorStatus_t readJitCache(backend::DeviceKey const& device, char const* fileName)
        {
            return cache().read(fileName, device.archName);
        }
    } // namespace ke
} // namespace hiptensor
