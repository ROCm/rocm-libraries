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

#include "ClientProblemFactory.hpp"
#include "DataInitialization.hpp"

#include <Tensile/ScaleAlphaVec.hpp>
#include <Tensile/FusedA2AKernArg.hpp>
#include <Tensile/SliceAlignment.hpp>

#include "TimingInstrumentation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace TensileLite
{
    namespace Client
    {
        std::vector<int> resolveHybridAssignmentPolicies(po::variables_map const& args)
        {
            std::vector<int> result{0};
            if(args.count("streamk-hybrid-mode"))
            {
                auto raw = args["streamk-hybrid-mode"].as<std::vector<int>>();
                for(auto value : raw)
                    if(value < 0 || value > 2)
                        throw std::invalid_argument("streamk-hybrid-mode must be 0, 1, or 2");
                if(!raw.empty())
                    result = std::move(raw);
            }
            if(args.count("hybrid-assignment-policy"))
            {
                std::vector<int> policy;
                for(auto const& value : args["hybrid-assignment-policy"].as<std::vector<std::string>>())
                {
                    if(value == "Default")
                        policy.push_back(0);
                    else if(value == "DynamicWorkQueue")
                        policy.push_back(1);
                    else if(value == "Auto")
                        policy.push_back(2);
                    else
                        throw std::invalid_argument("hybrid-assignment-policy must be Default, DynamicWorkQueue, or Auto");
                }
                if(args.count("streamk-hybrid-mode")
                   && policy != result)
                    throw std::invalid_argument("Conflicting hybrid-assignment-policy and streamk-hybrid-mode");
                if(!policy.empty())
                    result = std::move(policy);
            }
            return result;
        }

        ClientProblemFactory::ClientProblemFactory(po::variables_map const& args)
            : ClientProblemFactory(args, 0, 1)
        {
        }

        ClientProblemFactory::ClientProblemFactory(po::variables_map const& args,
                                                   size_t                    sliceIdx,
                                                   size_t                    sliceCount)
            : m_problemSizes(args["problem-size"].as<std::vector<std::vector<size_t>>>())
            , m_sliceIdx(sliceIdx)
            , m_sliceCount(sliceCount)
            , m_stridedBatched(args["strided-batched"].as<bool>())
            , m_batchMode(args["batch-mode"].as<int>())
            , m_groupedGemm(args["grouped-gemm"].as<bool>())
            , m_sparse(args["sparse"].as<int>())
            , m_highPrecisionAccumulate(args["high-precision-accumulate"].as<bool>())
            , m_kernelLanguage(args["kernel-language"].as<KernelLanguage>())
            , m_performanceMetric(args["performance-metric"].as<PerformanceMetric>())
            , m_deterministicMode(args["deterministic-mode"].as<bool>())
            , m_cEqualsD(args["c-equal-d"].as<bool>())
            , m_deviceScalarAlpha(args["device-scalar-alpha"].as<bool>())
            , m_uniformSummationOrder(args["uniform-summation-order"].as<int>())
            , m_biasTypeArgs(std::vector<rocisa::DataType>(1, rocisa::DataType::Float))
            , m_gateTypeArgs(std::vector<rocisa::DataType>(1, rocisa::DataType::Float))
            , m_factorDimArgs(std::vector<int>(1, 0))
            , m_activationType(ActivationType::None)
            , m_activationNoGuard(false)
            , m_activationEnumArg(std::vector<ActivationType>(1, ActivationType::None))
            , m_streamKHybridMode(std::vector<int>(1, 0))
            , m_computeInputTypeA(rocisa::DataType::Float)
            , m_computeInputTypeB(rocisa::DataType::Float)
            , m_f32XdlMathOp(rocisa::DataType::Float)
            , m_activationComputeType(rocisa::DataType::Float)
            , m_useUserArgs(false)
            , m_mxBlockA(args["mx-a-block"].as<int>())
            , m_mxBlockB(args["mx-b-block"].as<int>())
            , m_mxBlockFreeA(args["mx-a-free-block"].as<int>())
            , m_mxBlockFreeB(args["mx-b-free-block"].as<int>())
            , m_padMXScaleTensorFreeDim(false)
            , m_swizzleTensorA(false)
            , m_swizzleTensorB(false)
            , m_fusedA2A(args["fused-a2a"].as<FusedA2A>())
            , m_worlds(args.count("world") ? args["world"].as<std::vector<int>>()
                                           : std::vector<int>())
            , m_fusedA2AExtents(args.count("fused-a2a-extent")
                                    ? args["fused-a2a-extent"].as<std::vector<int>>()
                                    : std::vector<int>())
            , m_a2aStagingKeep(args.count("a2a-staging-keep")
                               && args["a2a-staging-keep"].as<bool>())
            , m_metadataLayout(args["metadata-layout"].as<int>())
            , m_aOps(args["a-ops"].as<TensorOps>())
            , m_bOps(args["b-ops"].as<TensorOps>())
            , m_cOps(args["c-ops"].as<TensorOps>())
            , m_dOps(args["d-ops"].as<TensorOps>())
        {
            using std::static_pointer_cast;

            if(m_batchMode < 0
               || m_batchMode
                      >= static_cast<int>(ContractionProblemGemm::BATCHMODE::BATCHMODE_COUNT))
                throw std::invalid_argument("batch-mode must be 0 (strided) or 1 (pointer array)");

            bool const pointerArrayBatch
                = m_batchMode
                  == static_cast<int>(ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
            if(pointerArrayBatch && !m_stridedBatched)
                throw std::invalid_argument(
                    "batch-mode=1 requires a universal strided-batched problem");
            if(pointerArrayBatch && m_groupedGemm)
                throw std::invalid_argument("batch-mode=1 does not support grouped GEMM");
            if(pointerArrayBatch && m_sparse)
                throw std::invalid_argument("batch-mode=1 does not support sparse GEMM");

            if(m_fusedA2A != FusedA2A::Disabled)
            {
                if(m_fusedA2A != FusedA2A::GemmA2A && m_fusedA2AExtents.empty())
                    for(auto const& sizes : m_problemSizes)
                        m_fusedA2AExtents.push_back(
                            static_cast<int>(sizes.at(m_fusedA2A == FusedA2A::A2AGemm ? 3 : 0)));

                if(m_worlds.size() != m_problemSizes.size()
                   || m_fusedA2AExtents.size() != m_problemSizes.size())
                    throw std::invalid_argument(
                        concatenate("fused-a2a ",
                                    ToString(m_fusedA2A),
                                    " needs one world and one fused-a2a-extent per problem-size; "
                                    "got ",
                                    m_worlds.size(),
                                    " and ",
                                    m_fusedA2AExtents.size(),
                                    " for ",
                                    m_problemSizes.size()));
                for(int world : m_worlds)
                    if(!fusedA2AWorldSizeValid(world))
                        throw std::invalid_argument(concatenate(
                            "world=", world, " is out of range [1, ", FUSED_A2A_MAX_RANKS, "]"));
                for(size_t i = 0; i < m_fusedA2AExtents.size(); i++)
                {
                    int const extent = m_fusedA2AExtents[i];
                    int const k      = static_cast<int>(m_problemSizes[i].at(3));
                    int const m      = static_cast<int>(m_problemSizes[i].at(0));
                    if(m_fusedA2A == FusedA2A::A2AGemm  ? extent != k
                       : m_fusedA2A == FusedA2A::GemmRS ? extent != m
                                                        : extent < 1)
                        throw std::invalid_argument(concatenate(
                            "fused-a2a-extent=",
                            extent,
                            m_fusedA2A == FusedA2A::A2AGemm  ? concatenate(" must equal K=", k)
                            : m_fusedA2A == FusedA2A::GemmRS ? concatenate(" must equal M=", m)
                                                             : std::string(" must be >= 1")));
                }
            }
            else if(!m_worlds.empty() || !m_fusedA2AExtents.empty())
                throw std::invalid_argument("world and fused-a2a-extent apply only with fused-a2a");

            if(m_mxBlockA || m_mxBlockB)
            {
                hipDeviceProp_t prop;
                int deviceIdx = args.count("device-idx") ? args["device-idx"].as<int>() : 0;
                {
                    ScopedTimer timer("factory_hip_get_device_properties");
                    HIP_CHECK_EXC(hipGetDeviceProperties(&prop, deviceIdx));
                }
                std::string archName(prop.gcnArchName);
                m_padMXScaleTensorFreeDim = (archName.find("gfx950") != std::string::npos);
            }

            // The problem layout comes only from the identifier; without it there are no
            // free/batch/bound indices to build problems from.
            if(!args.count("problem-identifier"))
                throw std::runtime_error("Currently only accepts identifier as input.");
            ContractionProblemGemm::IdentifierToIndices(args["problem-identifier"].as<std::string>(),
                                                        m_freeIndices,
                                                        m_batchIndices,
                                                        m_boundIndices,
                                                        m_aOps,
                                                        m_bOps,
                                                        m_cOps,
                                                        m_dOps);

            // Slice factory of --split-devices N. --split-dim M: M becomes this device's share
            // (A split, B replicated). --split-dim N: N becomes its share (B split, A replicated).
            // The shares are cut in createProblems, once D's type and strides are known: they are
            // rounded so every device's D slice starts on 256 bytes when that is nearly free.
            if(m_sliceCount > 1)
            {
                m_splitN   = args["split-dim"].as<std::string>() == "N";
                if(args.count("split-align")
                   && !SliceAlignment::parseMode(args["split-align"].as<std::string>(),
                                                 m_splitAlign))
                    throw std::runtime_error("--split-align must be auto, off or force");
                auto mFree = std::find_if(m_freeIndices.begin(),
                                          m_freeIndices.end(),
                                          [&](auto const& f) { return f.isA != m_splitN; });
                if(mFree == m_freeIndices.end())
                    throw std::runtime_error(concatenate("--split-devices: problem has no free index in ",
                                                         m_splitN ? "B" : "A"));
                m_splitFree        = *mFree;
                m_fullProblemSizes = m_problemSizes;
            }

            // Default datatype
            rocisa::DataType type = rocisa::DataType::None;
            if(args.count("type"))
            {
                type = args["type"].as<rocisa::DataType>();
            }

            // Should add problem type in ClientParamters.ini
            auto dummy     = ContractionProblemGemm::GetDummy();
            auto tensors   = dummy.tensors();
            auto constants = dummy.constants();
            m_tensorTypes.resize(tensors.size());
            m_tensorStrides.resize(tensors.size());
            m_constantTypes.resize(constants.size());
            m_constantValues.resize(constants.size());
            m_constantRandom.assign(constants.size(), false);
            const auto initializationSeed = args["init-seed"].as<unsigned int>();
            // Get types and values from the information from ContractionProblem
            // May contain useless information for ClientProblemFactory
            // Get tensor types
            for(size_t i = 0; i < tensors.size(); i++)
            {
                std::string typeName = tensors[i].getName() + "-type";
                if(args.count(typeName))
                {
                    m_tensorTypes[i] = args[typeName].as<rocisa::DataType>();
                }
                else
                {
                    m_tensorTypes[i] = type;
                }
                std::string strideName = tensors[i].getName() + "-strides";
                if(args.count(strideName))
                {
                    m_tensorStrides[i] = args[strideName].as<std::vector<std::vector<size_t>>>();
                }
                else
                {
                    m_tensorStrides[i] = std::vector<std::vector<size_t>>();
                }
            }

            // MX scale element types: use dedicated options (see main.cpp mx-a-type / mx-b-type).
            // Do not rely on the generic tensor loop alone — args.count("mx-a-type") is often false
            // when the value only comes from program_options default_value or from the INI merge.
            m_tensorTypes[ContractionProblemGemm::TENSOR::MXSA]
                = args["mx-a-type"].as<rocisa::DataType>();
            m_tensorTypes[ContractionProblemGemm::TENSOR::MXSB]
                = args["mx-b-type"].as<rocisa::DataType>();

            // Get constant types
            for(size_t i = 0; i < constants.size(); i++)
            {
                std::string typeName = constants[i].name + "-type";
                if(args.count(typeName))
                {
                    m_constantTypes[i] = args[typeName].as<rocisa::DataType>();
                }
                else
                {
                    m_constantTypes[i] = type;
                }
                std::string valueName = "init-" + constants[i].name;
                if(args.count(valueName))
                {
                    auto mode           = args[valueName].as<InitMode>();
                    m_constantValues[i] = hostnumericsDoubleValue(
                        mode,
                        DataInitializationKey{initializationSeed,
                                              stableDataInitializationStream(valueName)});
                    m_constantRandom[i] = IsRandomLike(mode);
                }
                else
                {
                    m_constantValues[i] = 0;
                }
            }

            if(args.count("activation-compute-type"))
                m_activationComputeType = args["activation-compute-type"].as<rocisa::DataType>();

            if(args.count("use-e"))
                m_useE = args["use-e"].as<bool>();

            if(args.count("use-gradient"))
                m_useGradient = args["use-gradient"].as<bool>();

            if(args.count("output-amaxD"))
                m_outputAmaxD = args["output-amaxD"].as<bool>();
            if(args.count("output-peerD"))
                m_outputPeerD = args["output-peerD"].as<bool>();

            if(args.count("bias-type-args"))
                m_biasTypeArgs = args["bias-type-args"].as<std::vector<rocisa::DataType>>();
            if(args.count("scaleAlphaVec-type-args"))
                m_scaleAlphaVecTypeArgs
                    = args["scaleAlphaVec-type-args"].as<std::vector<rocisa::DataType>>();
            if(args.count("factor-dim-args"))
                m_factorDimArgs = args["factor-dim-args"].as<std::vector<int>>();
            if(args.count("activation-type"))
                m_activationType = args["activation-type"].as<ActivationType>();
            if(args.count("activation-no-guard"))
                m_activationNoGuard = args["activation-no-guard"].as<bool>();
            if(args.count("activation-enum-args"))
                m_activationEnumArg
                    = args["activation-enum-args"].as<std::vector<ActivationType>>();
            m_streamKHybridMode = resolveHybridAssignmentPolicies(args);
            if(args.count("use-bias"))
                m_useBias = args["use-bias"].as<int>();
            if(args.count("bias-source"))
                m_biasSrc = args["bias-source"].as<int>();
            if(args.count("use-gate-residual"))
                m_useGateResidual = args["use-gate-residual"].as<bool>();
            if(args.count("gate-type-args"))
                m_gateTypeArgs = args["gate-type-args"].as<std::vector<rocisa::DataType>>();
            if(args.count("use-scaleAB"))
                m_useScaleAB = args["use-scaleAB"].as<std::string>();
            if(args.count("use-scaleCD"))
                m_useScaleCD = args["use-scaleCD"].as<bool>();
            if(args.count("use-scaleAlphaVec"))
                m_useScaleAlphaVec = args["use-scaleAlphaVec"].as<int>();
            if(!validScaleAlphaVecMode(m_useScaleAlphaVec))
                throw std::invalid_argument("use-scaleAlphaVec must be 0, 1, 2, 3, 5, 6, or 7");
            if(args["device-scalar-alpha"].empty())
                m_deviceScalarAlpha = scaleAlphaSupportsDeviceScalar(m_useScaleAlphaVec);
            if(m_deviceScalarAlpha && !m_useScaleAlphaVec)
                throw std::invalid_argument(
                    "device-scalar-alpha requires use-scaleAlphaVec to be enabled");
            if(m_deviceScalarAlpha
               && std::count(m_scaleAlphaVecTypeArgs.begin(),
                             m_scaleAlphaVecTypeArgs.end(),
                             rocisa::DataType::None))
                throw std::invalid_argument(
                    "scaleAlphaVec-type-args None cannot run with device-scalar-alpha: the device "
                    "scalar is read through the scaleAlphaVec pointer");
            if(args.count("max-workspace-size"))
                m_maxWorkspaceSize = args["max-workspace-size"].as<size_t>();

            if(args.count("compute-input-type-A"))
            {
                //accept mix-types (i.g. Float8BFloat8); there no need to set m_computeInputTypeA and m_computeInputTypeB
                m_computeInputTypeA = args["compute-input-type-A"].as<rocisa::DataType>();
            }

            if(args.count("compute-input-type-B"))
            {
                //accept mix-types (i.g. Float8BFloat8); there no need to set m_computeInputTypeA and m_computeInputTypeB
                m_computeInputTypeB = args["compute-input-type-B"].as<rocisa::DataType>();
            }

            if(args.count("f32-xdl-math-op"))
            {
                m_f32XdlMathOp = args["f32-xdl-math-op"].as<rocisa::DataType>();
            }

            if(args.count("swizzle-tensor-a"))
            {
                m_swizzleTensorA = args["swizzle-tensor-a"].as<bool>();
            }

            if(args.count("swizzle-tensor-b"))
            {
                m_swizzleTensorB = args["swizzle-tensor-b"].as<bool>();
            }

            if(args.count("use-user-args"))
            {
                m_useUserArgs = args["use-user-args"].as<bool>();
            }

            if(m_groupedGemm)
            {
                auto problems = std::make_shared<ContractionProblemGroupedGemm>();
                createProblems(problems->gemms);
                m_problems.push_back(static_pointer_cast<ContractionProblem>(problems));
            }
            else
            {
                std::vector<ContractionProblemGemm> v;
                createProblems(v);
                for(auto& it : v)
                {
                    auto problem     = std::make_shared<ContractionProblemGemm>();
                    (*problem.get()) = it;
                    m_problems.push_back(static_pointer_cast<ContractionProblem>(problem));
                }
            }

            // --split-devices N: also build, per device, the problems for its slice of M.
            int splitM = args.count("split-devices") ? args["split-devices"].as<int>() : 1;
            if(m_sliceCount == 1 && splitM > 1)
            {
                if(m_groupedGemm)
                    throw std::runtime_error("--split-devices does not support --grouped-gemm");
                for(int d = 0; d < splitM; d++)
                    m_slices.push_back(std::make_unique<ClientProblemFactory>(args, d, splitM));
                for(size_t i = 0; i < m_problems.size(); i++)
                    m_problemIndex.emplace(m_problems[i].get(), i);
            }
        }

        // Rows (or columns) of the split dimension each of the first sliceCount-1 devices takes,
        // cut from the full-size problem. Plain is total / sliceCount, rounded up as --split-align
        // says so that every cut matrix's slice starts on 256 bytes; see
        // Tensile/SliceAlignment.hpp. The cut matrices are the ones PartitionedGemm gives the rule
        // (the split operand, C and D), so the client runs the slices the library runs, although
        // its A, B and C are per-device buffers whose slices start at the buffer.
        size_t ClientProblemFactory::splitShare(ContractionProblemGemm const& full) const
        {
            // 256 bytes = 2048 bits; elementSize is a float and fractional for fp4 and fp6.
            auto const bits = [](TensorDescriptor const& t) {
                return static_cast<int64_t>(
                    std::llround(DataTypeInfo::Get(t.dataType()).elementSize * 8.0f));
            };
            auto const step = [](TensorDescriptor const& t, size_t dim) {
                return static_cast<int64_t>(t.strides().at(dim));
            };
            auto const&                         op = m_splitN ? full.b() : full.a();
            std::vector<SliceAlignment::Matrix> cut{
                {m_splitN ? "B" : "A", step(op, m_splitFree.i), bits(op)},
                {"C", step(full.c(), m_splitFree.c), bits(full.c())},
                {"D", step(full.d(), m_splitFree.d), bits(full.d())}};
            size_t total = full.d().sizes().at(m_splitFree.d);
            auto   r     = SliceAlignment::split(
                static_cast<int64_t>(total), m_sliceCount, cut, m_splitAlign);
            if(r.share == 0)
                throw std::runtime_error(concatenate("--split-devices=",
                                                     m_sliceCount,
                                                     " is larger than ",
                                                     m_splitN ? "N=" : "M=",
                                                     total));
            if(m_sliceIdx == 0)
                for(auto const& line : SliceAlignment::hints(
                        r, m_splitN ? SliceAlignment::Dim::N : SliceAlignment::Dim::M, m_sliceCount))
                    std::cout << "--split-devices: " << line << std::endl;
            return static_cast<size_t>(r.share);
        }

        size_t ClientProblemFactory::numSlices() const
        {
            return m_slices.empty() ? 1 : m_slices.size();
        }

        ContractionProblem* ClientProblemFactory::sliceProblem(ContractionProblem const* full,
                                                               size_t device) const
        {
            if(m_slices.empty())
                return const_cast<ContractionProblem*>(full);
            auto it = m_problemIndex.find(full);
            if(it != m_problemIndex.end())
                return m_slices.at(device)->m_problems.at(it->second).get();
            throw std::runtime_error("[ClientProblemFactory] problem is not from this factory");
        }

        size_t ClientProblemFactory::sliceOffsetInD(ContractionProblem const* full,
                                                    size_t                    device) const
        {
            auto const* gemm = dynamic_cast<ContractionProblemGemm const*>(full);
            if(m_slices.empty() || gemm == nullptr)
                return 0;
            auto const& free = m_slices[0]->m_splitFree;
            // The share the slice factories cut this problem with.
            size_t share = m_slices[0]->m_splitShares.at(m_problemIndex.at(full));
            return device * share * gemm->d().strides().at(free.d);
        }

        std::vector<size_t> ClientProblemFactory::sliceBatchOffsets(ContractionProblem const* full,
                                                                    size_t                    device,
                                                                    size_t tensor) const
        {
            auto const* gemm
                = dynamic_cast<ContractionProblemGemm const*>(sliceProblem(full, device));
            if(gemm == nullptr)
                throw std::runtime_error("[ClientProblemFactory] batch offsets need a GEMM problem");
            if(tensor > ContractionProblemGemm::TENSOR::D)
                throw std::runtime_error(
                    "[ClientProblemFactory] batch offsets are for A, B, C and D only");

            // The same layout as the batch pointer arrays DataInitialization builds.
            auto const&         desc = gemm->tensors()[tensor];
            std::vector<size_t> sizes, strides;
            for(auto const& batch : gemm->batchIndices())
            {
                const size_t dim = tensor == ContractionProblemGemm::TENSOR::A   ? batch.a
                                   : tensor == ContractionProblemGemm::TENSOR::B ? batch.b
                                   : tensor == ContractionProblemGemm::TENSOR::C ? batch.c
                                                                                 : batch.d;
                sizes.push_back(desc.sizes().at(dim));
                strides.push_back(desc.strides().at(dim));
            }
            const size_t elementBytes
                = static_cast<size_t>(std::ceil(std::max(1.0f, desc.elementBytes())));

            std::vector<size_t> coord(sizes.size(), 0);
            std::vector<size_t> offsets(CoordCount(sizes.begin(), sizes.end()), 0);
            for(size_t idx = 0; idx < offsets.size(); idx++)
            {
                CoordNumbered(idx, coord.begin(), coord.end(), sizes.begin(), sizes.end());
                for(size_t i = 0; i < sizes.size(); i++)
                    offsets[idx] += coord[i] * strides[i] * elementBytes;
            }
            return offsets;
        }

        ClientProblemFactory const& ClientProblemFactory::sliceFactory(size_t device) const
        {
            return m_slices.empty() ? *this : *m_slices.at(device);
        }

        ClientProblemFactory::~ClientProblemFactory() = default;

        std::vector<std::shared_ptr<ContractionProblem>> const&
            ClientProblemFactory::problems() const
        {
            return m_problems;
        }

        void ClientProblemFactory::createProblems(std::vector<ContractionProblemGemm>& rv)
        {
            rv.clear();
            int biasSize       = std::max(1, (int)m_biasTypeArgs.size());
            int scaleAlphaVecSize = std::max(1, (int)m_scaleAlphaVecTypeArgs.size());
            int gateSize       = std::max(1, (int)m_gateTypeArgs.size());
            int activationSize = std::max(1, (int)m_activationEnumArg.size());
            const int vectorAlphaMode = scaleAlphaVectorMode(m_useScaleAlphaVec);
            int factorDimSize  = std::max(
                1, vectorAlphaMode == 3 || m_useBias == 3 ? (int)m_factorDimArgs.size() : 1);
            // StreamK=5 hybrid-mode toggle variants. When the YAML sets
            // StreamKHybridMode: [0, 1] each base problem is replayed
            // twice (one static pass, one dynamic pass) so a single
            // tlrun invocation covers both code paths of an SK5 kernel.
            int streamKHybridModeSize = std::max(1, (int)m_streamKHybridMode.size());
            rv.reserve(m_problemSizes.size() * activationSize * biasSize * scaleAlphaVecSize
                       * gateSize * factorDimSize * streamKHybridModeSize);

            std::vector<size_t> aStrides, bStrides, cStrides, dStrides, eStrides, biasStrides,
                gateStrides;

            if(m_tensorStrides[ContractionProblemGemm::TENSOR::A].size() == 1)
                aStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::A][0];
            if(m_tensorStrides[ContractionProblemGemm::TENSOR::B].size() == 1)
                bStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::B][0];
            if(m_tensorStrides[ContractionProblemGemm::TENSOR::C].size() == 1)
                cStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::C][0];
            if(m_tensorStrides[ContractionProblemGemm::TENSOR::D].size() == 1)
                dStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::D][0];
            if(m_tensorStrides[ContractionProblemGemm::TENSOR::E].size() == 1)
                eStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::E][0];
            if(m_tensorStrides[ContractionProblemGemm::TENSOR::BIAS].size() == 1)
                biasStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::BIAS][0];
            if(m_tensorStrides[ContractionProblemGemm::TENSOR::GATE_RESIDUAL].size() == 1)
                gateStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::GATE_RESIDUAL][0];

            // Outer loop is intentionally kept at the same indentation
            // as the inner factor/bias/activation/problem-size loops to
            // avoid re-indenting ~200 lines of unrelated body code.
            for(int m = 0; m < streamKHybridModeSize; m++)
            {
            for(int l = 0; l < factorDimSize; l++)
            {
                for(int k = 0; k < biasSize; k++)
                {
                    // A None entry runs that variant with a null bias or scaleAlphaVec pointer.
                    const bool biasIsNone = k < (int)m_biasTypeArgs.size()
                                            && m_biasTypeArgs[k] == rocisa::DataType::None;
                    const int  useBias    = biasIsNone ? 0 : m_useBias;
                    // Kept at the k loop's indentation, like the streamk-hybrid-mode loop.
                    for(int v = 0; v < scaleAlphaVecSize; v++)
                    {
                    const bool scaleAlphaVecIsNone
                        = v < (int)m_scaleAlphaVecTypeArgs.size()
                          && m_scaleAlphaVecTypeArgs[v] == rocisa::DataType::None;
                    const int scaleAlphaVecMode = scaleAlphaVecIsNone ? 0 : vectorAlphaMode;
                    const rocisa::DataType scaleAlphaVecType
                        = v < (int)m_scaleAlphaVecTypeArgs.size()
                              ? m_scaleAlphaVecTypeArgs[v]
                              : m_constantTypes[ContractionProblemGemm::CONST::ALPHA];
                    for(int g = 0; g < gateSize; g++)
                    {
                        for(int j = 0; j < activationSize; j++)
                        {
                            for(int i = 0; i < m_problemSizes.size(); i++)
                            {
                                if(m_tensorStrides[ContractionProblemGemm::TENSOR::A].size()
                                == m_problemSizes.size())
                                    aStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::A][i];
                                if(m_tensorStrides[ContractionProblemGemm::TENSOR::B].size()
                                == m_problemSizes.size())
                                    bStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::B][i];
                                if(m_tensorStrides[ContractionProblemGemm::TENSOR::C].size()
                                == m_problemSizes.size())
                                    cStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::C][i];
                                if(m_tensorStrides[ContractionProblemGemm::TENSOR::D].size()
                                == m_problemSizes.size())
                                    dStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::D][i];
                                if(m_tensorStrides[ContractionProblemGemm::TENSOR::E].size()
                                == m_problemSizes.size())
                                    eStrides = m_tensorStrides[ContractionProblemGemm::TENSOR::E][i];
                                if(m_tensorStrides[ContractionProblemGemm::TENSOR::BIAS].size()
                                == m_problemSizes.size())
                                    biasStrides
                                        = m_tensorStrides[ContractionProblemGemm::TENSOR::BIAS][i];
                                if(m_tensorStrides[ContractionProblemGemm::TENSOR::GATE_RESIDUAL].size()
                                == m_problemSizes.size())
                                    gateStrides
                                        = m_tensorStrides[ContractionProblemGemm::TENSOR::GATE_RESIDUAL][i];

                                if(!m_deviceScalarAlpha && useBias && scaleAlphaVecMode
                                   && useBias != scaleAlphaVecMode)
                                    continue;

                                int factorDim = (scaleAlphaVecMode == 1 || useBias == 1)   ? 0
                                                : (scaleAlphaVecMode == 2 || useBias == 2) ? 1
                                                : (scaleAlphaVecMode == 3 || useBias == 3)
                                                    ? m_factorDimArgs[l]
                                                    : 0;
                                auto make = [&](std::vector<size_t> const& sizes,
                                                std::vector<size_t> const& aS,
                                                std::vector<size_t> const& bS,
                                                std::vector<size_t> const& cS,
                                                std::vector<size_t> const& dS) {
                                    return ContractionProblemGemm::FromIndexSizes(
                                    m_freeIndices,
                                    m_batchIndices,
                                    m_boundIndices,
                                    sizes,
                                    m_tensorTypes[ContractionProblemGemm::TENSOR::A],
                                    aS,
                                    m_aOps,
                                    m_tensorTypes[ContractionProblemGemm::TENSOR::B],
                                    bS,
                                    m_bOps,
                                    m_tensorTypes[ContractionProblemGemm::TENSOR::C],
                                    cS,
                                    m_cOps,
                                    m_tensorTypes[ContractionProblemGemm::TENSOR::D],
                                    dS,
                                    m_dOps,
                                    m_constantValues[ContractionProblemGemm::CONST::BETA]);
                                };
                                // Per-problem copies: the strides above may be shared by all problems.
                                auto aS = aStrides, bS = bStrides, cS = cStrides, dS = dStrides;
                                if(m_sliceCount > 1)
                                {
                                    // The problem at the full size. Its descriptors give the
                                    // strides along the split dimension and the element sizes
                                    // that the share is rounded with.
                                    auto probe       = make(m_fullProblemSizes[i], aS, bS, cS, dS);
                                    auto fullStrides = [&](ContractionProblemGemm::TENSOR t) {
                                        return probe.tensors()[t].strides();
                                    };
                                    size_t total = m_fullProblemSizes[i].at(m_splitFree.d);
                                    size_t share = splitShare(probe);
                                    auto sliceSizes = m_fullProblemSizes[i];
                                    sliceSizes.at(m_splitFree.d)
                                        = m_sliceIdx + 1 < m_sliceCount
                                              ? share
                                              : total - share * (m_sliceCount - 1);

                                    auto retighten = [&](ContractionProblemGemm::TENSOR t,
                                                         std::vector<size_t>&           strides) {
                                        // Strides that were tight for the full size are tight for
                                        // this slice too. Padded strides stay as given.
                                        if(strides.empty())
                                            return;
                                        auto const& desc  = probe.tensors()[t];
                                        auto        sizes = desc.sizes();
                                        TensorDescriptor tight(
                                            "", desc.dataType(), sizes.begin(), sizes.end());
                                        if(tight.strides() == strides)
                                            strides.clear();
                                    };
                                    // The split operand (A for M, B for N) and C shrink with the
                                    // slice; the other operand is replicated whole.
                                    if(!m_splitN)
                                        retighten(ContractionProblemGemm::TENSOR::A, aS);
                                    else
                                        retighten(ContractionProblemGemm::TENSOR::B, bS);
                                    retighten(ContractionProblemGemm::TENSOR::C, cS);
                                    // D keeps the full strides: the slice sits inside a full-size D
                                    // at its final offset, where an all-gather can add the peers'.
                                    // A partial list (a padded ld with the other entries left at
                                    // the default) is resolved against the full sizes, so the batch
                                    // stride is that of the full D and not that of the slice.
                                    dS = fullStrides(ContractionProblemGemm::TENSOR::D);
                                    if(m_cEqualsD)
                                        cS = dS;
                                    rv.push_back(make(sliceSizes, aS, bS, cS, dS));
                                    m_splitShares.push_back(share);
                                }
                                else
                                {
                                    rv.push_back(make(m_problemSizes[i], aS, bS, cS, dS));
                                }

                                rv.back().setComputeInputTypeA(m_computeInputTypeA);
                                rv.back().setComputeInputTypeB(m_computeInputTypeB);
                                // A device scalar replaces the inline alpha, but its value is not
                                // available while constructing the problem. A random alpha or beta
                                // is drawn again for the launch (DataInitialization), so the value
                                // drawn here can differ from it. Do not select an AlphaValue- or
                                // BetaValue-specialized solution from either.
                                constexpr auto alphaIdx = ContractionProblemGemm::CONST::ALPHA;
                                constexpr auto betaIdx  = ContractionProblemGemm::CONST::BETA;
                                rv.back().setAlphaRestriction(
                                    m_deviceScalarAlpha || m_constantRandom[alphaIdx]
                                        ? ScalarValue::Any
                                        : toScalarValueEnum(m_constantValues[alphaIdx]));
                                if(m_constantRandom[betaIdx])
                                    rv.back().setBetaRestriction(ScalarValue::Any);
                                rv.back().setCEqualsD(m_cEqualsD);
                                rv.back().setAlphaType(
                                    m_constantTypes[ContractionProblemGemm::CONST::ALPHA]);
                                rv.back().setBetaType(
                                    m_constantTypes[ContractionProblemGemm::CONST::BETA]);
                                rv.back().setStridedBatched(m_stridedBatched);
                                rv.back().setBatchMode(
                                    static_cast<ContractionProblemGemm::BATCHMODE>(m_batchMode));
                                rv.back().setHighPrecisionAccumulate(m_highPrecisionAccumulate);
                                rv.back().setUseGradient(m_useGradient);
                                rv.back().setParams().setUniformSummationOrder(m_uniformSummationOrder);
                                rv.back().setUseBias(useBias);
                                rv.back().setUseGateResidual(m_useGateResidual);
                                rv.back().setUseE(m_useE);
                                rv.back().setOutputAmaxD(m_outputAmaxD);
                                rv.back().setOutputPeerD(m_outputPeerD);
                                rv.back().setKernelLanguage(m_kernelLanguage);
                                rv.back().setPerformanceMetric(m_performanceMetric);
                                rv.back().setDeterministicMode(m_deterministicMode);
                                rv.back().setSparse(m_sparse, m_metadataLayout);
                                rv.back().setActivationType(m_activationType);
                                rv.back().setWorkspaceSize(m_maxWorkspaceSize);
                                rv.back().setSwizzleTensorA(m_swizzleTensorA);
                                rv.back().setSwizzleTensorB(m_swizzleTensorB);
                                rv.back().setFusedA2A(m_fusedA2A);
                                if(m_fusedA2A != FusedA2A::Disabled)
                                {
                                    if(m_fusedA2A == FusedA2A::GemmA2A
                                       && static_cast<size_t>(m_fusedA2AExtents[i])
                                              > rv.back().freeSizeA(0))
                                        throw std::invalid_argument(
                                            concatenate("fused-a2a-extent=",
                                                        m_fusedA2AExtents[i],
                                                        " exceeds M=",
                                                        rv.back().freeSizeA(0)));
                                    rv.back().setWorld(m_worlds[i]);
                                    rv.back().setFusedA2AExtent(m_fusedA2AExtents[i]);
                                    rv.back().setA2AStagingKeep(m_a2aStagingKeep);
                                    if(m_fusedA2A == FusedA2A::A2AGemm
                                       && rv.back().boundSize(0) % m_worlds[i] != 0)
                                        throw std::invalid_argument(
                                            concatenate("K=",
                                                        rv.back().boundSize(0),
                                                        " is not a multiple of world=",
                                                        m_worlds[i]));
                                    if(m_fusedA2A == FusedA2A::GemmRS
                                       && rv.back().freeSizeB(0) % m_worlds[i] != 0)
                                        throw std::invalid_argument(
                                            concatenate("N=",
                                                        rv.back().freeSizeB(0),
                                                        " is not a multiple of world=",
                                                        m_worlds[i]));
                                    rv.back().setA2ABuf();
                                }
                                if(k < m_biasTypeArgs.size())
                                {
                                    auto length
                                        = (m_biasSrc == ContractionProblemGemm::TENSOR::B)
                                            ? rv.back().d().sizes()[1]
                                        : (useBias == 1
                                            || (m_biasSrc != ContractionProblemGemm::TENSOR::D))
                                            ? rv.back().d().sizes()[0]
                                            : rv.back().d().sizes()[factorDim];
                                    bool isBiasOutput = m_useGradient ? true : false;
                                    auto biasStride   = biasStrides.size() < 3 ? 0 : biasStrides[2];
                                    rv.back().setBias(
                                        m_biasTypeArgs[k],
                                        length,
                                        biasStride,
                                        isBiasOutput,
                                        static_cast<ContractionProblemGemm::TENSOR>(m_biasSrc),
                                        factorDim);
                                }
                                else
                                {
                                    rv.back().setBias(rocisa::DataType::None, 0, 0);
                                }
                                if(m_useGateResidual)
                                {
                                    auto const& d     = rv.back().d();
                                    auto const& gs    = gateStrides.empty() ? d.strides() : gateStrides;
                                    rocisa::DataType gType = (g < (int)m_gateTypeArgs.size())
                                                                ? m_gateTypeArgs[g]
                                                                : rocisa::DataType::None;
                                    rv.back().setGateResidual(gType, d.sizes(), gs);
                                }
                                if(m_useE)
                                {
                                    bool isEOutput = true;
                                    if(m_useGradient)
                                        isEOutput = false;
                                    rv.back().setE(m_tensorTypes[ContractionProblemGemm::TENSOR::E],
                                                rv.back().d().sizes(),
                                                eStrides,
                                                isEOutput);
                                }
                                if(m_outputAmaxD)
                                {
                                    bool isOutput = true;
                                    rv.back().setAmaxD(
                                        m_tensorTypes[ContractionProblemGemm::TENSOR::AMAXD], isOutput);
                                    rv.back().setSynchronizer(rocisa::DataType::Int32, 1);
                                }
                                else
                                {
                                    rv.back().setSynchronizer(
                                        m_constantTypes[ContractionProblemGemm::CONST::ALPHA], 409600);
                                }
                                if(j < m_activationEnumArg.size())
                                {
                                    rv.back().setParams().setActivationEnum(m_activationEnumArg[j]);
                                }
                                else
                                {
                                    rv.back().setActivationType(m_activationType);
                                }
                                rv.back().setActivationNoGuard(m_activationNoGuard);
                            rv.back().setUseScaleAB(m_useScaleAB);
                            if(m_useScaleAB == "Scalar")
                            {
                                rv.back().setScaleA(
                                    m_constantTypes[ContractionProblemGemm::CONST::ALPHA], 1);
                                rv.back().setScaleB(
                                    m_constantTypes[ContractionProblemGemm::CONST::ALPHA], 1);
                            }
                            else if(m_useScaleAB == "Vector")
                            {
                                rv.back().setScaleA(
                                    m_constantTypes[ContractionProblemGemm::CONST::ALPHA],
                                    rv.back().d().sizes()[0]);
                                rv.back().setScaleB(
                                    m_constantTypes[ContractionProblemGemm::CONST::ALPHA],
                                    rv.back().d().sizes()[1]);
                            }
                            rv.back().setUseScaleCD(m_useScaleCD);
                            if(m_useScaleCD)
                            {
                                rv.back().setScaleC(
                                    m_constantTypes[ContractionProblemGemm::CONST::BETA]);
                                rv.back().setScaleD(
                                    m_constantTypes[ContractionProblemGemm::CONST::BETA]);
                            }
                            rv.back().setUseScaleAlphaVec(m_deviceScalarAlpha
                                                             ? ScaleAlphaVecDeviceScalarBit
                                                             : scaleAlphaVecMode);
                            rv.back().setParams().setDeviceScalarAlpha(m_deviceScalarAlpha);
                            rv.back().setScaleAlphaVec(
                                scaleAlphaVecType,
                                m_deviceScalarAlpha ? 1 : rv.back().d().sizes()[factorDim],
                                factorDim);
                            rv.back().setGroupedGemm(m_groupedGemm);
                            rv.back().setF32XdlMathOp(m_f32XdlMathOp);
                            rv.back().setActivationComputeType(m_activationComputeType);
                            rv.back().setUseDeviceUserArguments(m_useUserArgs);
                            if(m_mxBlockA)
                            {
                                rv.back().setMXScaleA(m_tensorTypes[ContractionProblemGemm::TENSOR::MXSA], m_mxBlockA, {}, m_padMXScaleTensorFreeDim, m_mxBlockFreeA);
                            }
                            if(m_mxBlockB)
                            {
                                rv.back().setMXScaleB(m_tensorTypes[ContractionProblemGemm::TENSOR::MXSB], m_mxBlockB, {}, m_padMXScaleTensorFreeDim, m_mxBlockFreeB);
                            }
                            // StreamK=5 hybrid-mode toggle. Accepts the full
                            // tri-state {0=OFF (static), 1=ON (dynamic per-XCD
                            // work-queue), 2=AUTO (heuristic)}. The reference
                            // path is unaffected by the choice, so all three
                            // values validate cleanly against the CPU ref.
                            // YAML sweep tests should prefer [0, 1] to
                            // guarantee both deterministic sub-paths are
                            // exercised; AUTO is most useful when overriding
                            // from the command line (e.g.
                            // `--streamk-hybrid-mode 2`) to exercise the
                            // runtime heuristic end-to-end on a real problem.
                            if(m < (int)m_streamKHybridMode.size())
                            {
                                rv.back().setParams().setStreamKTileSchedulingMode(
                                    m_streamKHybridMode[m]);
                            }
                            } // for i
                        } // for j
                    } // for g
                    } // for v
                } // for k
            } // for l
            } // streamk-hybrid-mode outer loop (for m)
        }
    } // namespace Client
} // namespace TensileLite
