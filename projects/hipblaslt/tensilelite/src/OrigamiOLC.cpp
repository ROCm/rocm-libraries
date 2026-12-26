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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#if ORIGAMI_ENABLE_OLC

#include <Tensile/OrigamiOLC.hpp>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/hip/HipHardware.hpp>

#include <Tensile/PredictionLibrary.hpp>

#include <origami/nn/olc/loaded_model.hpp>
#include <origami/nn/nn.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <mutex>
#include <system_error>
#include <thread>

namespace TensileLite
{
    namespace OrigamiOLC
    {
        namespace
        {
            std::mutex& loadMutex()
            {
                static std::mutex m;
                return m;
            }

            // Model path -> handle (invalid_handle when refused): one load per model file.
            std::map<std::string, origami::nn::model_handle_t>& loaded()
            {
                static std::map<std::string, origami::nn::model_handle_t> l;
                return l;
            }

            Logger& loggerSlot()
            {
                static Logger l;
                return l;
            }

            Logger& acceptedSlot()
            {
                static Logger l;
                return l;
            }

            Logger& refusedSlot()
            {
                static Logger l;
                return l;
            }

            // A/B type code of the file names holding each class's prediction rows.
            char const* fileToken(std::string const& dtype)
            {
                return dtype == "bf16"    ? "BB"
                       : dtype == "tf32"  ? "SS"
                       : dtype == "fp8"   ? "F8F8"
                       : dtype == "fp16"  ? "HH"
                       : dtype == "mxfp4" ? "F4F4"
                                          : nullptr;
            }

            bool inClass(ContractionSolution::ProblemType const& t, std::string const& dtype)
            {
                using rocisa::DataType;
                if(dtype == "bf16")
                    return t.aType == DataType::BFloat16 && t.bType == DataType::BFloat16;
                if(dtype == "fp8")
                    return t.aType == DataType::Float8 && t.bType == DataType::Float8
                           && t.cType == DataType::BFloat16 && t.dType == DataType::BFloat16;
                if(dtype == "fp16")
                    return t.aType == DataType::Half && t.bType == DataType::Half;
                if(dtype == "mxfp4")
                    return t.aType == DataType::Float4 && t.bType == DataType::Float4;
                return t.aType == DataType::Float && t.bType == DataType::Float
                       && t.cType == DataType::Float && t.dType == DataType::Float
                       && t.f32XdlMathOp == DataType::XFloat32;
            }

            // The transposes and data types of a row's problems, as findTopSolutions gives
            // them to Origami (uniform summation order on, the default).
            origami::problem_t rowProblem(ContractionSolution::ProblemType const& t)
            {
                origami::problem_t p;
                p.a_transpose = t.transA ? origami::transpose_t::T : origami::transpose_t::N;
                p.b_transpose = t.transB ? origami::transpose_t::T : origami::transpose_t::N;
                p.a_dtype     = datatypeToAnalyticalDatatype(t.aType);
                p.b_dtype     = datatypeToAnalyticalDatatype(t.bType);
                p.c_dtype     = datatypeToAnalyticalDatatype(t.cType);
                p.d_dtype     = datatypeToAnalyticalDatatype(t.dType);
                p.mi_dtype    = t.f32XdlMathOp == rocisa::DataType::XFloat32
                                    ? origami::data_type_t::XFloat32
                                    : datatypeToAnalyticalDatatype(t.computeInputTypeA);
                p.uniform_summation_order = true;
                return p;
            }
        } // namespace

        bool enabled()
        {
            static const bool on = [] {
                const char* v = std::getenv("HIPBLASLT_ORIGAMI_OLC");
                return v != nullptr && std::strcmp(v, "1") == 0;
            }();
            return on;
        }

        std::vector<std::string> const& dtypes()
        {
            static const std::vector<std::string> d{"bf16", "tf32", "fp8", "fp16", "mxfp4"};
            return d;
        }

        char const* logicClass(std::string const& logicStem)
        {
            const std::string prefix = "TensileLibrary_";
            if(logicStem.rfind(prefix, 0) != 0)
                return nullptr;
            const auto        start = prefix.size();
            const std::string token = logicStem.substr(start, logicStem.find('_', start) - start);
            for(auto const& dtype : dtypes())
                if(token == fileToken(dtype))
                    return dtype.c_str();
            return nullptr;
        }

        char const* problemClass(ContractionProblemGemm const& problem)
        {
            using rocisa::DataType;
            if(problem.a().dataType() == DataType::BFloat16
               && problem.b().dataType() == DataType::BFloat16)
                return "bf16";
            if(problem.a().dataType() == DataType::Float && problem.b().dataType() == DataType::Float
               && problem.c().dataType() == DataType::Float
               && problem.d().dataType() == DataType::Float
               && problem.f32XdlMathOp() == DataType::XFloat32)
                return "tf32";
            // Plain F8BS: Float8 compute input, unset or scalar A/B scales. Vector (A/B or alpha)
            // and MX-block scaling and swizzled operands keep Origami's order.
            if(problem.a().dataType() == DataType::Float8 && problem.b().dataType() == DataType::Float8
               && problem.c().dataType() == DataType::BFloat16
               && problem.d().dataType() == DataType::BFloat16
               && problem.computeInputTypeA() == DataType::Float8
               && problem.computeInputTypeB() == DataType::Float8
               && (problem.useScaleAB().empty() || problem.useScaleAB() == "Scalar")
               && problem.useScaleAlphaVec() == 0 && problem.mxBlockA() == 0
               && problem.mxBlockB() == 0 && !problem.swizzleTensorA() && !problem.swizzleTensorB())
                return "fp8";
            // Experimental: MXFP4, Float4 A and B with MX blocks of 32, operands not swizzled.
            if(problem.a().dataType() == DataType::Float4
               && problem.b().dataType() == DataType::Float4 && problem.mxBlockA() == 32
               && problem.mxBlockB() == 32 && !problem.swizzleTensorA()
               && !problem.swizzleTensorB())
                return "mxfp4";
            // Experimental: half-precision A and B (HHS, HSS).
            if(problem.a().dataType() == DataType::Half && problem.b().dataType() == DataType::Half)
                return "fp16";
            return nullptr;
        }

        bool libraryManifest(std::string const&                                 libdir,
                             std::string const&                                 arch,
                             std::string const&                                 dtype,
                             std::vector<origami::nn::olc::manifest_entry_t>& out,
                             std::string&                                       error)
        {
            namespace olc = origami::nn::olc;
            std::vector<olc::library_row_t> rows;
            if(!libraryRows(libdir, arch, dtype, rows, error))
                return false;
            std::vector<olc::library_kernel_t> kernels;
            for(auto& row : rows)
                kernels.insert(kernels.end(),
                               std::make_move_iterator(row.kernels.begin()),
                               std::make_move_iterator(row.kernels.end()));
            out = olc::canonical_manifest(kernels);
            return true;
        }

        bool libraryFiles(std::string const&        libdir,
                          std::string const&        arch,
                          std::string const&        dtype,
                          std::vector<std::string>& out,
                          std::string&              error)
        {
            namespace fs      = std::filesystem;
            char const* token = fileToken(dtype);
            if(token == nullptr)
            {
                error = "unknown dtype class " + dtype;
                return false;
            }
            // Logic stem -> file. A stem has one file per build (.dat, .dat.zlib or .yaml); if a
            // directory holds more, the first in name order is read (.dat before .yaml).
            std::map<std::string, std::string> byStem;
            std::error_code                    ec;
            for(fs::directory_iterator it(libdir, ec), end; !ec && it != end; it.increment(ec))
            {
                if(!it->is_regular_file(ec))
                    continue;
                const std::string name   = it->path().filename().string();
                const auto        period = name.find('.');
                if(period == std::string::npos)
                    continue;
                const std::string stem      = name.substr(0, period);
                const std::string extension = name.substr(period);
                if(extension != ".dat" && extension != ".dat.zlib" && extension != ".yaml")
                    continue;
                if(stem.rfind("TensileLibrary_", 0) != 0 || stem.find(arch) == std::string::npos
                   || stem.find("_lazy_") != std::string::npos)
                    continue;
                const auto start = std::string("TensileLibrary_").size();
                if(stem.substr(start, stem.find('_', start) - start) != token)
                    continue;
                auto found = byStem.try_emplace(stem, name).first;
                if(name < found->second)
                    found->second = name;
            }
            if(ec)
            {
                error = "cannot list " + libdir + ": " + ec.message();
                return false;
            }
            out.clear();
            for(auto const& file : byStem)
                out.push_back(file.second);
            return true;
        }

        bool libraryRows(std::string const&                            libdir,
                         std::string const&                            arch,
                         std::string const&                            dtype,
                         std::vector<origami::nn::olc::library_row_t>& out,
                         std::string&                                  error)
        {
            namespace olc = origami::nn::olc;
            namespace fs  = std::filesystem;
            std::vector<std::string> files;
            if(!libraryFiles(libdir, arch, dtype, files, error))
                return false;

            // Files load on a few threads; each observes the rows it deserializes on its own
            // thread (the observer is thread-local). Every loaded file is alive until its rows
            // are collected, so the thread count also bounds the extra memory.
            using Row    = ProblemPredictionLibrary<ContractionProblemGemm, ContractionSolution>;
            using Rows   = std::vector<olc::library_row_t>;
            auto loadOne = [&](std::string const& path, Rows& found) {
                const std::function<void(Row const&)> collect = [&](Row const& row) {
                    olc::library_row_t r;
                    r.name = fs::path(path).filename().string();
                    for(std::size_t i = 0; i < row.solution_list.size(); ++i)
                    {
                        auto const& solution = row.solution_list[i].second;
                        if(!inClass(solution->problemType, dtype))
                            continue;
                        if(r.kernels.empty())
                            r.problem = rowProblem(solution->problemType);
                        olc::library_kernel_t k;
                        k.name   = solution->name();
                        k.index  = row.solution_list[i].first;
                        k.config = row.origami_config_list[i];
                        k.fields.num_loads_coalesced_a = solution->sizeMapping.NumLoadsCoalescedA;
                        k.fields.num_loads_coalesced_b = solution->sizeMapping.NumLoadsCoalescedB;
                        r.kernels.push_back(std::move(k));
                    }
                    if(!r.kernels.empty())
                        found.push_back(std::move(r));
                };
                Row::deserializeObserver = &collect;
                bool ok                  = false;
                try
                {
                    ok = LoadLibraryFile<ContractionProblemGemm, ContractionSolution>(path)
                         != nullptr;
                }
                catch(std::exception const&)
                {
                }
                Row::deserializeObserver = nullptr;
                return ok;
            };
            constexpr std::size_t    kMaxLoadThreads = 8;
            const std::size_t        threads         = std::min<std::size_t>(
                {files.size(),
                 std::max<std::size_t>(1, std::thread::hardware_concurrency()),
                 kMaxLoadThreads});
            std::vector<Rows>        found(files.size());
            std::vector<char>        loadedOk(files.size(), 0);
            std::atomic<std::size_t> next{0};
            auto                     work = [&] {
                for(std::size_t f; (f = next.fetch_add(1)) < files.size();)
                    loadedOk[f] = loadOne((fs::path(libdir) / files[f]).string(), found[f]);
            };
            // The helpers are joined on every exit from this scope. If one cannot be started,
            // the files it would have taken are loaded by the threads that did start (this
            // one included): they all pull from the same counter.
            struct Joiner
            {
                std::vector<std::thread> threads;
                ~Joiner()
                {
                    for(auto& t : threads)
                        if(t.joinable())
                            t.join();
                }
            } pool;
            try
            {
                for(std::size_t t = 1; t < threads; ++t)
                    pool.threads.emplace_back(work);
            }
            catch(std::system_error const&)
            {
            }
            work();
            for(auto& t : pool.threads)
                t.join();
            out.clear();
            for(std::size_t f = 0; f < files.size(); ++f)
            {
                if(!loadedOk[f])
                {
                    error = "cannot load " + (fs::path(libdir) / files[f]).string();
                    return false;
                }
                out.insert(out.end(),
                           std::make_move_iterator(found[f].begin()),
                           std::make_move_iterator(found[f].end()));
            }
            if(out.empty())
            {
                error = "no " + dtype + " prediction-row kernels in " + libdir;
                return false;
            }
            return true;
        }

        std::string logicVariant(std::string const& logicStem, std::string* baseStem)
        {
            const std::string d      = "_Dijk";
            const auto        archAt = logicStem.rfind('_');
            const auto        dAt    = logicStem.rfind(d + "_");
            if(baseStem)
                *baseStem = logicStem;
            if(archAt == std::string::npos || dAt == std::string::npos
               || dAt + d.size() >= archAt)
                return {};
            const auto variantAt = dAt + d.size() + 1;
            if(baseStem)
                *baseStem = logicStem.substr(0, dAt + d.size()) + logicStem.substr(archAt);
            return logicStem.substr(variantAt, archAt - variantAt);
        }

        std::string modelPathForLogic(std::string const& logicStem,
                                      std::string const& libdir,
                                      std::string*       how)
        {
            namespace nn = origami::nn;
            std::string       baseStem;
            const std::string variant = logicVariant(logicStem, &baseStem);
            std::string path = nn::index_weights_path(logicStem, nn::backend_id_t::olc_v1, libdir);
            std::string rule = "index entry of the logic file";
            if(path.empty() && !variant.empty())
            {
                path = nn::index_weights_path(baseStem, nn::backend_id_t::olc_v1, libdir);
                rule = "base model of " + variant + " (index entry of " + baseStem + ")";
            }
            if(path.empty())
                return {};
            const std::string ext = ".orr";
            if(!variant.empty() && path.size() > ext.size()
               && path.compare(path.size() - ext.size(), ext.size(), ext) == 0)
            {
                std::string suffix = variant;
                std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
                const std::string tuned
                    = path.substr(0, path.size() - ext.size()) + "_" + suffix + ext;
                std::error_code ec;
                if(std::filesystem::is_regular_file(tuned, ec))
                {
                    if(how)
                        *how = "fine-tune for " + variant + " of "
                               + std::filesystem::path(path).filename().string();
                    return tuned;
                }
            }
            if(how)
                *how = rule;
            return path;
        }

        origami::nn::model_handle_t loadForLogic(std::string const& logicStem,
                                                 std::string const& libdir)
        {
            namespace nn = origami::nn;
            namespace olc = origami::nn::olc;
            std::string       how;
            const std::string path = modelPathForLogic(logicStem, libdir, &how);
            if(path.empty())
                return nn::invalid_handle;

            std::lock_guard<std::mutex> lock(loadMutex());
            if(auto it = loaded().find(path); it != loaded().end())
                return it->second;

            // The stem's arch is its last field (..._gfx950), its dtype class its type token.
            const char*       dtype  = logicClass(logicStem);
            const std::string arch   = logicStem.substr(logicStem.rfind('_') + 1);
            auto              status = olc::status_t::incompatible;
            std::string       detail;
            auto              handle = nn::invalid_handle;
            if(dtype == nullptr)
                detail = "logic file " + logicStem + " is in no dtype class";
            else
            {
                std::string                       error;
                std::vector<olc::manifest_entry_t> library;
                if(!libraryManifest(libdir, arch, dtype, library, error))
                    detail = "cannot read the kernel library: " + error;
                else
                    handle = nn::load_olc_model(
                        path, olc::deployment_t{arch, dtype, &library}, &status, &detail);
            }
            const std::string cls = dtype ? dtype : "?";
            if(handle >= 0)
            {
                if(acceptedSlot())
                    acceptedSlot()("Origami OLC " + cls + " model " + path + ": " + detail
                                   + "; for " + logicStem + " (" + how + ")");
            }
            else if(refusedSlot())
                refusedSlot()("Origami OLC " + cls + " model rejected (" + olc::to_string(status)
                              + "): " + path + ": " + detail + "; using stock Origami ranking for "
                              + cls + "; for " + logicStem + " (" + how + ")");
            loaded()[path] = handle;
            return handle;
        }

        void setLoadLoggers(Logger accepted, Logger refused)
        {
            acceptedSlot() = std::move(accepted);
            refusedSlot()  = std::move(refused);
        }

        void setCallLogger(Logger logger)
        {
            loggerSlot() = std::move(logger);
        }

        Logger const& callLogger()
        {
            return loggerSlot();
        }
    } // namespace OrigamiOLC
} // namespace TensileLite

#endif // ORIGAMI_ENABLE_OLC
