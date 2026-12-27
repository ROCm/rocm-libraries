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

#pragma once

#if ORIGAMI_ENABLE_OLC

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <origami/nn/olc/library_stamp.hpp>
#include <origami/nn/olc/types.hpp>
#include <origami/nn/types.hpp>

#include <Tensile/ContractionProblem_fwd.hpp>
#include <Tensile/ContractionSolution_fwd.hpp>
#include <Tensile/Tensile_fwd.hpp>
#include <Tensile/Utils.hpp>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    /**
     * Origami Learned Correction (OLC, origami/nn/olc): a learned correction that re-orders
     * Origami's top candidates in ProblemPredictionLibrary, as the olc backend of
     * origami::rank_configs (inference_mode_t::analytical_rerank).
     *
     * Off unless HIPBLASLT_ORIGAMI_OLC=1. A prediction row's model is the one origami_nn_index
     * in its library directory maps the row's logic stem (or, for a CU/ID variant of a logic
     * file, its base stem) to (backend olc), or a variant fine-tune next to it
     * (modelPathForLogic), loaded when the row
     * is deserialized, once per model file, and used only if it matches this build (feature schema) and
     * its manifest diff accepts that library (libraryManifest): kernels may be
     * removed, and added when their gated structural values were seen in training. Dtype
     * classes: "bf16" (A and B BFloat16), "tf32" (A/B/C/D Float with F32XdlMathOp XFloat32,
     * i.e. compute type f32_fast_xf32 / c_xf32_r), "fp8" (plain F8BS: A/B Float8 with Float8
     * compute input, C/D BFloat16, A/B scales unset or scalar, no alpha vector, MX blocks or
     * swizzled operands) and, experimental, "fp16" (A and B Half). Strict f32, every other
     * dtype, other FP8 problems and every call the model declines keep Origami's order.
     *
     * Tuned entries take precedence: Equality and Range rows are walked before the
     * PredictionMatching row (ExactLogicLibrary), their picks are returned unchanged, and the
     * model only re-orders the prediction row's own candidates.
     */
    namespace OrigamiOLC
    {
        using Logger = std::function<void(std::string const&)>;

        /// HIPBLASLT_ORIGAMI_OLC=1 (read once).
        TENSILELITEHOST_EXPORT bool enabled();

        /// The dtype classes a model can be loaded for.
        TENSILELITEHOST_EXPORT std::vector<std::string> const& dtypes();

        /// Dtype class of the logic files named TensileLibrary_<BB|SS|F8F8|HH>_*: "bf16", "tf32",
        /// "fp8", "fp16" or null.
        TENSILELITEHOST_EXPORT char const* logicClass(std::string const& logicStem);

        /// Dtype class of a problem: "bf16", "tf32", "fp8", "fp16" or null.
        TENSILELITEHOST_EXPORT char const* problemClass(ContractionProblemGemm const& problem);

        /**
         * Variant of a logic stem: the tokens between the D tensor and the arch of
         * TensileLibrary_..._Cijk_Dijk[_<variant>]_<arch>, e.g. "CU96" or "CU256_ID75a0"; "" for
         * a base stem. @p baseStem (if given) gets the stem without them.
         */
        TENSILELITEHOST_EXPORT std::string logicVariant(std::string const& logicStem,
                                                        std::string*       baseStem = nullptr);

        /**
         * Model file of a logic stem in @p libdir, "" if none:
         *  1. base model: the origami_nn_index entry (backend olc) of the stem, or, if it has
         *     none, of its base stem (logicVariant), so every variant uses its base's model;
         *  2. for a stem with a variant, a fine-tune named <base model>_<variant in lower case>.orr
         *     next to the base model (e.g. origami_olc_gfx1250_bf16_cu96.orr for the CU96 stems
         *     whose base model is origami_olc_gfx1250_bf16.orr) replaces it when the file exists.
         * Base stems resolve exactly as their index entry says. @p how (if given) says which
         * rule applied.
         */
        TENSILELITEHOST_EXPORT std::string modelPathForLogic(std::string const& logicStem,
                                                             std::string const& libdir,
                                                             std::string*       how = nullptr);

        /**
         * The OLC model of @p logicStem in @p libdir (modelPathForLogic), loaded with
         * origami::nn::load_olc_model for the stem's arch and dtype class and the kernel library
         * in @p libdir. Each model file is loaded once; its outcome goes to the load loggers.
         * @return origami::nn::invalid_handle if the stem has no model or it is refused.
         */
        TENSILELITEHOST_EXPORT origami::nn::model_handle_t
                               loadForLogic(std::string const& logicStem, std::string const& libdir);

        /**
         * The logic files of libdir for a dtype class, in name order: the files
         * TensileLibrary_<BB|SS|F8F8>_*<arch>* (not the lazy master) in a format a build writes,
         * .dat, .dat.zlib or .yaml (HIPBLASLT_ENABLE_YAML). The logic stem of a file is its name
         * up to the first '.', as the deserializer takes it; a stem is listed once.
         * @return false with @p error set if the class is unknown or libdir cannot be listed.
         */
        TENSILELITEHOST_EXPORT bool libraryFiles(std::string const&        libdir,
                                                 std::string const&        arch,
                                                 std::string const&        dtype,
                                                 std::vector<std::string>& out,
                                                 std::string&              error);

        /**
         * Canonical manifest of the PredictionMatching rows of libdir for a dtype class: the
         * files of libraryFiles, loaded with the regular deserializer; their prediction rows'
         * kernels whose problem type is in the class, as origami::nn::olc::canonical_manifest.
         * The model exporter's library check reads the same files and rows.
         * @return false with @p error set if a file cannot be read or nothing is found.
         */
        TENSILELITEHOST_EXPORT bool
            libraryManifest(std::string const&                                 libdir,
                            std::string const&                                 arch,
                            std::string const&                                 dtype,
                            std::vector<origami::nn::olc::manifest_entry_t>& out,
                            std::string&                                       error);

        /**
         * The PredictionMatching rows libraryManifest reads, each with its kernels in the
         * class and the transposes and data types of its problems (the row's first kernel in
         * the class): what origami::nn::olc::check_library measures a library's coverage on.
         * Needs no device.
         * @return false with @p error set if a file cannot be read or nothing is found.
         */
        TENSILELITEHOST_EXPORT bool libraryRows(std::string const& libdir,
                                                std::string const& arch,
                                                std::string const& dtype,
                                                std::vector<origami::nn::olc::library_row_t>& out,
                                                std::string& error);

        /// Per entry of a prediction row's solution list, the position of the first entry with
        /// the same solutionName.
        template <typename SolutionList>
        std::vector<std::uint32_t> solutionNameIds(SolutionList const& solutions)
        {
            std::unordered_map<std::string_view, std::uint32_t> first;
            std::vector<std::uint32_t>                          ids(solutions.size());
            for(std::size_t i = 0; i < solutions.size(); ++i)
                ids[i] = first.emplace(solutions[i].second->solutionName,
                                       static_cast<std::uint32_t>(i))
                             .first->second;
            return ids;
        }

        /// Sinks for model loads (accepted, refused) and per-call outcomes; empty disables them.
        TENSILELITEHOST_EXPORT void          setLoadLoggers(Logger accepted, Logger refused);
        TENSILELITEHOST_EXPORT void          setCallLogger(Logger logger);
        TENSILELITEHOST_EXPORT Logger const& callLogger();

        /**
         * The caller's side of the re-rank in ProblemPredictionLibrary::findTopSolutions
         * (origami::nn::olc::rerank_source_t). The row applies no adjustment of the analytical
         * order of its own. A row config is a candidate if its solution passes the row's
         * predicates (@p matches) and is the first of its name (@p nameIds, solutionNameIds of
         * the row); its kernel fields are its sizeMapping's NumLoadsCoalesced. The predicate
         * verdicts it takes are kept by row position for the row's walk (verdict()).
         */
        template <typename MyProblem, typename MySolution, typename Matches>
        class RerankSource final : public origami::nn::olc::rerank_source_t
        {
        public:
            using SolutionList = std::vector<std::pair<int, std::shared_ptr<MySolution>>>;

            RerankSource(SolutionList const&               solutions,
                         std::vector<std::uint32_t> const& nameIds,
                         Matches const&                    matches)
                : m_solutions(solutions)
                , m_nameIds(nameIds)
                , m_matches(matches)
            {
            }

            /// Starts a re-rank of @p origamiProblem: candidate() and verdict() use the thread's
            /// scratch from here on.
            void activate(origami::problem_t const& origamiProblem)
            {
                m_origamiProblem = &origamiProblem;
                verdicts().assign(m_solutions.size(), kNoVerdict);
                accepted().clear();
                acceptedNames().clear();
            }

            bool candidate(origami::config_t const&              config,
                           origami::nn::olc::kernel_fields_t& fields) override
            {
                // The row's name ids are set with its model (deserialization).
                if(config.index >= m_solutions.size() || config.index >= m_nameIds.size())
                    return false;
                auto const& solution     = m_solutions[config.index].second;
                const bool  passed       = m_matches(solution);
                verdicts()[config.index] = passed ? 1 : 0;
                if(!passed)
                    return false;
                const std::uint32_t name = m_nameIds[config.index];
                for(const std::uint32_t taken : acceptedNames())
                    if(taken == name)
                        return false;
                accepted().push_back(solution.get());
                acceptedNames().push_back(name);
                fields.num_loads_coalesced_a = solution->sizeMapping.NumLoadsCoalescedA;
                fields.num_loads_coalesced_b = solution->sizeMapping.NumLoadsCoalescedB;
                return true;
            }

            /// The solution's library index and name ("C" rows of the training-data capture).
            std::string label(origami::config_t const& config) const override
            {
                if(config.index >= m_solutions.size())
                    return {};
                auto const& solution = m_solutions[config.index].second;
                return concatenate(solution->index, "\t", solution->name());
            }

            void outcome(origami::nn::olc::status_t status,
                         std::string const&           detail,
                         std::vector<size_t> const&   order) override
            {
                auto const& p = *m_origamiProblem;
                auto const& log = callLogger();
                if(!log)
                    return;
                if(status != origami::nn::olc::status_t::ok)
                {
                    log(concatenate("Origami OLC fallback (",
                                    origami::nn::olc::to_string(status),
                                    detail.empty() ? "" : ": ",
                                    detail,
                                    ") M=",
                                    p.size.m,
                                    " N=",
                                    p.size.n,
                                    " K=",
                                    p.size.k,
                                    " batch=",
                                    p.batch));
                    return;
                }
                log(concatenate("Origami OLC ok M=",
                                p.size.m,
                                " N=",
                                p.size.n,
                                " K=",
                                p.size.k,
                                " batch=",
                                p.batch,
                                ": top-1 ",
                                accepted()[0]->name(),
                                " -> ",
                                accepted()[order[0]]->name(),
                                " (Origami rank ",
                                order[0],
                                ")"));
            }

            /// 1 or 0 if candidate() took the predicate verdict of the row's solution at
            /// @p index, else -1.
            int verdict(std::size_t index) const
            {
                if(m_origamiProblem == nullptr || index >= verdicts().size())
                    return kNoVerdict;
                return verdicts()[index];
            }

        private:
            static constexpr std::int8_t kNoVerdict = -1;

            /// Per row position: kNoVerdict, or the predicate verdict candidate() took (0 or 1).
            static std::vector<std::int8_t>& verdicts()
            {
                thread_local std::vector<std::int8_t> v;
                return v;
            }
            static std::vector<MySolution const*>& accepted()
            {
                thread_local std::vector<MySolution const*> a;
                return a;
            }
            static std::vector<std::uint32_t>& acceptedNames()
            {
                thread_local std::vector<std::uint32_t> n;
                return n;
            }

            SolutionList const&               m_solutions;
            std::vector<std::uint32_t> const& m_nameIds;
            Matches const&                    m_matches;
            origami::problem_t const*         m_origamiProblem = nullptr;
        };
    } // namespace OrigamiOLC
} // namespace TensileLite

#endif // ORIGAMI_ENABLE_OLC
