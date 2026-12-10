// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <miopen/batched_transpose_sol.hpp>
#include <miopen/datatype.hpp>
#include <miopen/kernel_tuning_mode.hpp>
#include <miopen/op_kernel_args.hpp>
#include <miopen/solver_id.hpp>
#include <miopen/subbuffers.hpp>
#include <miopen/tensor_layout.hpp>

#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>

namespace miopen {
namespace solver {

template <class Element = std::size_t>
inline static std::array<Element, 5> GetNCDHW(const std::vector<std::size_t>& values)
{
    const auto cast = [](auto v) { return static_cast<Element>(v); };
    std::size_t n = 1, c = 1, d = 1, h = 1, w = 1;

    switch(values.size())
    {
    case 5: std::tie(n, c, d, h, w) = tien<5>(values); break;
    case 4: std::tie(n, c, h, w) = tien<4>(values); break;
    default: MIOPEN_THROW(miopenStatusBadParm);
    }

    return {cast(n), cast(c), cast(d), cast(h), cast(w)};
}

struct TransposeProblem
{
    TensorDescriptor input;
    const char* layout;
    std::string target_layout;

    TensorDescriptor GetPackedDescriptor(const std::string& packed_layout) const
    {
        const auto labels = tensor_layout_get_default(input.GetNumDims());
        auto strides      = std::vector<std::size_t>{};
        tensor_layout_to_strides(input.GetLengths(), labels, packed_layout, strides);
        return {input.GetType(), input.GetLengths(), strides};
    }

    TensorDescriptor GetOutputDescriptor() const { return GetPackedDescriptor(target_layout); }
};

using OldStyleTransposeProblem = std::tuple<const ExecutionContext*, const TransposeProblem*>;

struct TransposeInvokeParams : InvokeParams
{
    ConstData_t in;
    Data_t out;
    TensorDescriptor in_desc;
    TensorDescriptor out_desc;

    TransposeInvokeParams(ConstData_t in_,
                          Data_t out_,
                          TensorDescriptor in_desc_,
                          TensorDescriptor out_desc_)
        : in(in_), out(out_), in_desc(in_desc_), out_desc(out_desc_)
    {
    }

    std::size_t GetWorkspaceSize() const noexcept { return 0; }
    Data_t GetWorkspace() const noexcept { return nullptr; }
};

struct TransposePseudoSolver
{
    virtual ~TransposePseudoSolver()                                        = default;
    virtual std::string GetTranspose() const                                = 0;
    virtual bool IsApplicable(const TransposeProblem& problem) const        = 0;
    virtual ConvSolution GetSolution(const ExecutionContext& ctx,
                                     const TransposeProblem& problem) const = 0;

protected:
    TransposePseudoSolver()                             = default;
    TransposePseudoSolver(const TransposePseudoSolver&) = default;
};

template <class Derived, class Interface>
struct AnyImplementation
{
    AnyImplementation() : buffer(), copy(nullptr), p(nullptr) {}

    template <class Implementation>
    AnyImplementation(const Implementation& impl)
    {
        static_assert(sizeof(Implementation) == sizeof(Interface),
                      "Implementation must be stateless");
        static_assert(std::is_base_of<Interface, Implementation>{},
                      "Not derived class of the interface");
        copy = +[](const Storage& src, Storage& dst, Interface** interface) {
            new(std::addressof(dst)) Implementation(*StorageCast<const Implementation>(src));
            *interface = static_cast<Interface*>(StorageCast<Implementation>(dst));
        };

        new(std::addressof(buffer)) Implementation(impl);
        p = static_cast<Interface*>(StorageCast<Implementation>(buffer));
    }

    AnyImplementation(const Derived& rhs) : buffer(), copy(rhs.copy), p(nullptr)
    {
        copy(rhs.buffer, buffer, &p);
    }

    const Interface* get() const noexcept { return p; }
    const Interface& operator*() const noexcept { return *get(); }
    const Interface* operator->() const noexcept { return get(); }

    ~AnyImplementation() noexcept
    {
        if(p)
            p->~Interface();
    }

private:
    struct alignas(Interface) Storage
    {
        unsigned char data[sizeof(Interface)];
    };
    using Cloner = void (*)(const Storage&, Storage&, Interface**);

    template <class T, class S>
    static T* StorageCast(S&& s)
    {
        return reinterpret_cast<T*>(std::addressof(s));
    }

    Storage buffer;
    Cloner copy;
    Interface* p;
};

struct AnyTransposePseudoSolver : AnyImplementation<AnyTransposePseudoSolver, TransposePseudoSolver>
{
    AnyTransposePseudoSolver() = default;

    template <class Transpose>
    AnyTransposePseudoSolver(const Transpose& s)
        : AnyImplementation<AnyTransposePseudoSolver, TransposePseudoSolver>(s)
    {
    }

    AnyTransposePseudoSolver(const AnyTransposePseudoSolver& rhs)
        : AnyImplementation<AnyTransposePseudoSolver, TransposePseudoSolver>(rhs)
    {
    }
};

struct UniversalTransposeSolver : TransposePseudoSolver
{
    std::string GetTranspose() const override { return "*-*"; }

    bool IsApplicable(const TransposeProblem&) const override { return true; }

    ConvSolution GetSolution(const ExecutionContext& ctx,
                             const TransposeProblem& problem) const override
    {
        return MakeSolution(ctx.GetStream(), problem.input);
    }

    static constexpr const char* KernelName = "UniversalTranspose";

    class Fallback
    {
    public:
        explicit Fallback(Invoker prepared)
            : invoker(std::move(prepared)), state(invoker ? nullptr : std::make_shared<State>())
        {
        }

        const Invoker& Prepare(const Handle& handle, const TensorDescriptor& input) const
        {
            if(invoker)
                return invoker;

            std::call_once(state->once, [&] {
                const auto sln = MakeSolution(handle, input);
                // MakeSolution always installs the universal transpose factory.
                // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
                state->invoker =
                    handle.PrepareInvoker(sln.invoker_factory.value(), sln.construction_params);
            });
            return state->invoker;
        }

    private:
        struct State
        {
            std::once_flag once;
            Invoker invoker;
        };

        Invoker invoker;
        // Runtime dispatch and explicit preparation share state across copies of the invoker.
        std::shared_ptr<State> state;
    };

private:
    static ConvSolution MakeSolution(const Handle& handle, const TensorDescriptor& input)
    {
        auto sln = ConvSolution{};

        auto create_kernel = [&](const std::string& index_type) {
            const auto tensor_space = input.GetElementSize();
            const auto cus          = handle.GetMaxComputeUnits();
            auto build_params       = GetDataTypeKBP(input.GetType(), handle.GetDeviceName());

            constexpr std::size_t max_block_size = 256;
            const auto local_size                = max_block_size;
            // Note: std::max/min without explicit template params to avoid cppcheck false
            // positives when testing with -Dmax/-Dmin preprocessor defines
            const auto num_blocks =
                std::max(std::size_t{1}, (tensor_space + local_size - 1) / local_size);
            const auto capped_blocks = std::min(num_blocks, cus * 4);
            const auto global_size   = capped_blocks * local_size;

            build_params.Define("INDEX_TYPE", index_type);

            auto transposeKernel = KernelInfo{};
            transposeKernel.g_wk = {global_size, 1, 1};
            transposeKernel.l_wk = {local_size, 1, 1};

            transposeKernel.kernel_file  = "UniversalTranspose.cpp";
            transposeKernel.kernel_name  = KernelName;
            transposeKernel.comp_options = build_params.GenerateFor(kbp::HIP{});

            return transposeKernel;
        };

        sln.construction_params.emplace_back(create_kernel("uint32_t"));
        sln.construction_params.emplace_back(create_kernel("uint64_t"));

        sln.invoker_factory = MakeInvoker;
        return sln;
    }

public:
    static Invoker MakeInvoker(const std::vector<Kernel>& kernels)
    {
        return [kernels](const Handle& handle, const AnyInvokeParams& any_params) {
            const auto& params = any_params.CastTo<TransposeInvokeParams>();
            uint64_t max_index =
                std::max(params.in_desc.GetElementSpace(), params.out_desc.GetElementSpace());

            // Limit using uint32_t indices to about 4M elements as this seems to be the limit
            // for where it helps performance
            constexpr uint64_t u32_threshold = 4ull * 1024ull * 1024ull;
            if(max_index <= u32_threshold)
            {
                const auto& lens        = GetNCDHW<uint32_t>(params.in_desc.GetLengths());
                const auto& in_strides  = GetNCDHW<uint32_t>(params.in_desc.GetStrides());
                const auto& out_strides = GetNCDHW<uint32_t>(params.out_desc.GetStrides());

                // clang-format off
                handle.Run(kernels[0])(
                    params.in, params.out,
                    lens[0],        lens[1],        lens[2],        lens[3],        lens[4],
                    in_strides[0],  in_strides[1],  in_strides[2],  in_strides[3],  in_strides[4],
                    out_strides[0], out_strides[1], out_strides[2], out_strides[3], out_strides[4]
                );
                // clang-format on
            }
            else
            {
                const auto& lens        = GetNCDHW<uint64_t>(params.in_desc.GetLengths());
                const auto& in_strides  = GetNCDHW<uint64_t>(params.in_desc.GetStrides());
                const auto& out_strides = GetNCDHW<uint64_t>(params.out_desc.GetStrides());

                // clang-format off
                handle.Run(kernels[1])(
                    params.in, params.out,
                    lens[0],        lens[1],        lens[2],        lens[3],        lens[4],
                    in_strides[0],  in_strides[1],  in_strides[2],  in_strides[3],  in_strides[4],
                    out_strides[0], out_strides[1], out_strides[2], out_strides[3], out_strides[4]
                );
                // clang-format on
            }
        };
    }
};

template <std::size_t TileSizeX, std::size_t TileSizeY, std::size_t BlockSize>
struct TiledTransposeSolver : TransposePseudoSolver
{
    std::string GetTranspose() const override { return "*-*"; }

    bool IsApplicable(const TransposeProblem& problem) const override
    {
        const auto& in_strides  = problem.input.GetStrides();
        const auto out_desc     = problem.GetOutputDescriptor();
        const auto& out_strides = out_desc.GetStrides();

        const auto in_stride_w  = in_strides.back();
        const auto out_stride_w = out_strides.back();
        const auto in_stride_c  = in_strides.size() >= 2 ? in_strides[1] : 1;
        const auto out_stride_c = out_strides.size() >= 2 ? out_strides[1] : 1;

        const bool nchw_to_nhwc = (in_stride_w == 1 && out_stride_c == 1);
        const bool nhwc_to_nchw = (in_stride_c == 1 && out_stride_w == 1);

        return nchw_to_nhwc || nhwc_to_nchw;
    }

    ConvSolution GetSolution(const ExecutionContext& ctx,
                             const TransposeProblem& problem) const override
    {
        auto sln = ConvSolution{};

        auto create_kernel = [&](const std::string& index_type) {
            const auto& lens = problem.input.GetLengths();
            const auto cus   = ctx.GetStream().GetMaxComputeUnits();
            auto build_params =
                GetDataTypeKBP(problem.input.GetType(), ctx.GetStream().GetDeviceName());

            const auto n = lens.size() >= 1 ? lens[0] : 1;
            const auto c = lens.size() >= 2 ? lens[1] : 1;
            const auto d = lens.size() >= 5 ? lens[2] : 1;
            const auto h = lens.size() >= 4 ? lens[lens.size() - 2] : 1;
            const auto w = lens.size() >= 3 ? lens[lens.size() - 1] : 1;

            const auto tiles_c   = (c + TileSizeY - 1) / TileSizeY;
            const auto tiles_w   = (w + TileSizeX - 1) / TileSizeX;
            const auto num_tiles = n * d * h * tiles_c * tiles_w;

            // Cap blocks at 8 waves per CU
            const auto capped_blocks = std::min(num_tiles, cus * 8);
            const auto global_size   = capped_blocks * BlockSize;

            build_params.Define("INDEX_TYPE", index_type);
            build_params.Define("TILE_SIZE_X", TileSizeX);
            build_params.Define("TILE_SIZE_Y", TileSizeY);
            build_params.Define("BLOCK_SIZE", BlockSize);

            auto transposeKernel = KernelInfo{};
            transposeKernel.g_wk = {global_size, 1, 1};
            transposeKernel.l_wk = {BlockSize, 1, 1};

            transposeKernel.kernel_file  = "UniversalTranspose.cpp";
            transposeKernel.kernel_name  = "TiledTranspose";
            transposeKernel.comp_options = build_params.GenerateFor(kbp::HIP{});
            return std::move(transposeKernel);
        };

        sln.construction_params.emplace_back(create_kernel("uint32_t"));
        sln.construction_params.emplace_back(create_kernel("uint64_t"));

        sln.invoker_factory = [](const std::vector<Kernel>& kernels) {
            return [kernels](const Handle& handle, const AnyInvokeParams& any_params) {
                const auto& params = any_params.CastTo<TransposeInvokeParams>();

                uint64_t max_index =
                    std::max(params.in_desc.GetElementSpace(), params.out_desc.GetElementSpace());

                constexpr uint64_t u32_threshold = 4ull * 1024ull * 1024ull;
                if(max_index <= u32_threshold)
                {
                    const auto& lens    = GetNCDHW<uint32_t>(params.in_desc.GetLengths());
                    const auto& in_str  = GetNCDHW<uint32_t>(params.in_desc.GetStrides());
                    const auto& out_str = GetNCDHW<uint32_t>(params.out_desc.GetStrides());

                    // clang-format off
                    handle.Run(kernels[0])(
                        params.in, params.out,
                        lens[0],    lens[1],    lens[2],    lens[3],    lens[4],
                        in_str[0],  in_str[1],  in_str[2],  in_str[3],  in_str[4],
                        out_str[0], out_str[1], out_str[2], out_str[3], out_str[4]
                    );
                    // clang-format on
                }
                else
                {
                    const auto& lens    = GetNCDHW<uint64_t>(params.in_desc.GetLengths());
                    const auto& in_str  = GetNCDHW<uint64_t>(params.in_desc.GetStrides());
                    const auto& out_str = GetNCDHW<uint64_t>(params.out_desc.GetStrides());

                    // clang-format off
                    handle.Run(kernels[1])(
                        params.in, params.out,
                        lens[0],    lens[1],    lens[2],    lens[3],    lens[4],
                        in_str[0],  in_str[1],  in_str[2],  in_str[3],  in_str[4],
                        out_str[0], out_str[1], out_str[2], out_str[3], out_str[4]
                    );
                    // clang-format on
                }
            };
        };

        return sln;
    }
};

template <std::size_t VectorSize, std::size_t BlockSize>
struct VectorizedTransposeSolver : TransposePseudoSolver
{
    static_assert(VectorSize == 1 || VectorSize == 2 || VectorSize == 4,
                  "Vector size must be 1, 2, or 4");

    std::string GetTranspose() const override { return "*-*"; }

    bool IsApplicable(const TransposeProblem& problem) const override
    {
        const auto& in_strides  = problem.input.GetStrides();
        const auto& lens        = problem.input.GetLengths();
        const auto out_desc     = problem.GetOutputDescriptor();
        const auto& out_strides = out_desc.GetStrides();
        const auto type         = problem.input.GetType();
        if(type != miopenFloat && type != miopenHalf && type != miopenBFloat16)
            return false;
        if(in_strides.empty() || lens.empty())
            return false;

        const auto w_len        = lens.back();
        const auto in_stride_w  = in_strides.back();
        const auto out_stride_w = out_strides.back();

        const bool can_vectorize_in  = (in_stride_w == 1) && (w_len % VectorSize == 0);
        const bool can_vectorize_out = (out_stride_w == 1) && (w_len % VectorSize == 0);

        return can_vectorize_in || can_vectorize_out;
    }

    ConvSolution GetSolution(const ExecutionContext& ctx,
                             const TransposeProblem& problem) const override
    {
        auto sln = ConvSolution{};

        auto create_kernel = [&](const std::string& index_type) {
            const auto tensor_space = problem.input.GetElementSize();
            const auto cus          = ctx.GetStream().GetMaxComputeUnits();
            auto build_params =
                GetDataTypeKBP(problem.input.GetType(), ctx.GetStream().GetDeviceName());

            const auto num_blocks =
                std::max(std::size_t{1}, (tensor_space + BlockSize - 1) / BlockSize);
            // Cap blocks at 4 waves per CU
            const auto capped_blocks = std::min(num_blocks, cus * 4);
            const auto global_size   = capped_blocks * BlockSize;

            build_params.Define("INDEX_TYPE", index_type);
            build_params.Define("VECTOR_SIZE", VectorSize);
            build_params.Define("BLOCK_SIZE", BlockSize);

            auto transposeKernel = KernelInfo{};
            transposeKernel.g_wk = {global_size, 1, 1};
            transposeKernel.l_wk = {BlockSize, 1, 1};

            transposeKernel.kernel_file  = "UniversalTranspose.cpp";
            transposeKernel.kernel_name  = "VectorizedTranspose";
            transposeKernel.comp_options = build_params.GenerateFor(kbp::HIP{});
            return std::move(transposeKernel);
        };

        sln.construction_params.emplace_back(create_kernel("uint32_t"));
        sln.construction_params.emplace_back(create_kernel("uint64_t"));

        sln.invoker_factory = [](const std::vector<Kernel>& kernels) {
            return [kernels](const Handle& handle, const AnyInvokeParams& any_params) {
                const auto& params = any_params.CastTo<TransposeInvokeParams>();

                uint64_t max_index =
                    std::max(params.in_desc.GetElementSpace(), params.out_desc.GetElementSpace());

                constexpr uint64_t u32_threshold = 4ull * 1024ull * 1024ull;
                if(max_index <= u32_threshold)
                {
                    const auto& lens        = GetNCDHW<uint32_t>(params.in_desc.GetLengths());
                    const auto& in_strides  = GetNCDHW<uint32_t>(params.in_desc.GetStrides());
                    const auto& out_strides = GetNCDHW<uint32_t>(params.out_desc.GetStrides());
                    const bool can_vectorize_in =
                        (in_strides[4] == 1) && (lens[4] % VectorSize == 0);
                    const bool can_vectorize_out =
                        (out_strides[4] == 1) && (lens[4] % VectorSize == 0);

                    // clang-format off
                    handle.Run(kernels[0])(
                        params.in, params.out,
                        lens[0],        lens[1],        lens[2],        lens[3],        lens[4],
                        in_strides[0],  in_strides[1],  in_strides[2],  in_strides[3],  in_strides[4],
                        out_strides[0], out_strides[1], out_strides[2], out_strides[3], out_strides[4],
                        can_vectorize_in, can_vectorize_out
                    );
                    // clang-format on
                }
                else
                {
                    const auto& lens        = GetNCDHW<uint64_t>(params.in_desc.GetLengths());
                    const auto& in_strides  = GetNCDHW<uint64_t>(params.in_desc.GetStrides());
                    const auto& out_strides = GetNCDHW<uint64_t>(params.out_desc.GetStrides());
                    const bool can_vectorize_in =
                        (in_strides[4] == 1) && (lens[4] % VectorSize == 0);
                    const bool can_vectorize_out =
                        (out_strides[4] == 1) && (lens[4] % VectorSize == 0);

                    // clang-format off
                    handle.Run(kernels[1])(
                        params.in, params.out,
                        lens[0],        lens[1],        lens[2],        lens[3],        lens[4],
                        in_strides[0],  in_strides[1],  in_strides[2],  in_strides[3],  in_strides[4],
                        out_strides[0], out_strides[1], out_strides[2], out_strides[3], out_strides[4],
                        can_vectorize_in, can_vectorize_out
                    );
                    // clang-format on
                }
            };
        };

        return sln;
    }
};

/// \brief Traits for batched transpose layout transformations
/// Provides layout string for each transpose solution type
template <typename TransposeSolution>
struct BatchedTransposeTraits;

template <>
struct BatchedTransposeTraits<TransposeSolutionDefault2Nhwc>
{
    static constexpr const char* layout_transform = "NCHW-NHWC";
    static constexpr int ndims                    = 4;
};

template <>
struct BatchedTransposeTraits<TransposeSolutionNhwc2Default>
{
    static constexpr const char* layout_transform = "NHWC-NCHW";
    static constexpr int ndims                    = 4;
};

template <>
struct BatchedTransposeTraits<TransposeSolutionDefault2Ndhwc>
{
    static constexpr const char* layout_transform = "NCDHW-NDHWC";
    static constexpr int ndims                    = 5;
};

template <>
struct BatchedTransposeTraits<TransposeSolutionNdhwc2Default>
{
    static constexpr const char* layout_transform = "NDHWC-NCDHW";
    static constexpr int ndims                    = 5;
};

/// \brief Generic batched transpose solver template
/// Eliminates code duplication between NCHW<->NHWC transpose solvers by parameterizing
/// on the TransposeSolution type. Uses traits to provide the layout transformation string.
/// \tparam TransposeSolution The specific batched transpose solution class to use
///         (e.g., TransposeSolutionDefault2Nhwc, TransposeSolutionNhwc2Default)
template <typename TransposeSolution>
struct BatchedTransposeSolverImpl : TransposePseudoSolver
{
    std::string GetTranspose() const override
    {
        return BatchedTransposeTraits<TransposeSolution>::layout_transform;
    }

    bool IsApplicable(const TransposeProblem& problem) const override
    {
        auto pair = std::string(problem.layout) + "-" + problem.target_layout;
        if(pair != BatchedTransposeTraits<TransposeSolution>::layout_transform)
            return false;

        const auto& desc = problem.input;
        const auto& lens = desc.GetLengths();

        return BatchedTransposeSolution::IsApplicable(desc.GetType(), lens);
    }

    ConvSolution GetSolution(const ExecutionContext& ctx,
                             const TransposeProblem& problem) const override
    {
        auto transpose_sol = CreateTransposeSolution(ctx, problem.input);

        auto sln = ConvSolution{};
        sln.construction_params.push_back(transpose_sol.GetKernelInfo());

        // Capture kernel args by value for the invoker
        auto kernel_args = transpose_sol.GetKernelArg();

        sln.invoker_factory = [kernel_args](const std::vector<Kernel>& kernels) mutable {
            return [kernel_args, kernel = kernels.front()](
                       const Handle& handle, const AnyInvokeParams& any_params) mutable {
                const auto& params = any_params.CastTo<TransposeInvokeParams>();

                // Update src/dst pointers in kernel args
                kernel_args[0] = OpKernelArg(params.out); // dst
                kernel_args[1] = OpKernelArg(params.in);  // src

                handle.Run(kernel)(kernel_args);
            };
        };

        return sln;
    }

private:
    static TransposeSolution CreateTransposeSolution(const ExecutionContext& ctx,
                                                     const TensorDescriptor& desc)
    {
        const auto& lens     = desc.GetLengths();
        constexpr int n_dims = BatchedTransposeTraits<TransposeSolution>::ndims;

        const uint32_t n = static_cast<uint32_t>(lens[0]);
        const uint32_t c = static_cast<uint32_t>(lens[1]);

        if constexpr(n_dims == 4)
        {
            const uint32_t h = static_cast<uint32_t>(lens[2]);
            const uint32_t w = static_cast<uint32_t>(lens[3]);
            return TransposeSolution(ctx, desc.GetType(), n, c, h, w);
        }
        else // n_dims == 5
        {
            const uint32_t d = static_cast<uint32_t>(lens[2]);
            const uint32_t h = static_cast<uint32_t>(lens[3]);
            const uint32_t w = static_cast<uint32_t>(lens[4]);
            return TransposeSolution(ctx, desc.GetType(), n, c, d, h, w);
        }
    }
};

/// \brief High-performance NCHW to NHWC transpose using LDS-tiled batched transpose kernel
/// Uses TransposeSolutionDefault2Nhwc which provides coalesced memory access and shared memory
/// tiling for significantly better performance than the naive UniversalTransposeSolver.
using BatchedNchw2NhwcTransposeSolver = BatchedTransposeSolverImpl<TransposeSolutionDefault2Nhwc>;
using BatchedNcdhw2NdhwcTransposeSolver =
    BatchedTransposeSolverImpl<TransposeSolutionDefault2Ndhwc>;

/// \brief High-performance NHWC to NCHW transpose using LDS-tiled batched transpose kernel
/// Uses TransposeSolutionNhwc2Default which provides coalesced memory access and shared memory
/// tiling for significantly better performance than the naive UniversalTransposeSolver.
using BatchedNhwc2NchwTransposeSolver = BatchedTransposeSolverImpl<TransposeSolutionNhwc2Default>;
using BatchedNdhwc2NcdhwTransposeSolver =
    BatchedTransposeSolverImpl<TransposeSolutionNdhwc2Default>;

class SegmentedGpuBuffer
{
public:
    SegmentedGpuBuffer(const Handle& handle_, Data_t memory_, std::size_t offset_ = 0)
        : handle(&handle_), memory(memory_), offset(offset_)
    {
        assert(handle);
    }

    SegmentedGpuBuffer(SegmentedGpuBuffer&)             = delete;
    SegmentedGpuBuffer(SegmentedGpuBuffer&&)            = delete;
    SegmentedGpuBuffer& operator=(SegmentedGpuBuffer&)  = delete;
    SegmentedGpuBuffer& operator=(SegmentedGpuBuffer&&) = delete;

    miopen::shared<Data_t> operator()(std::size_t size)
    {
        const auto align = GetSubbufferAlignment(handle);
        offset += (align - offset) % align;

        auto subbuffer = handle->CreateSubBuffer(memory, offset, size);
        offset += size;

        return subbuffer;
    }

private:
    const Handle* handle;
    Data_t memory;
    std::size_t offset;
};

inline std::string SyncLayoutDims(const char* from, const char* to)
{
    if(strlen(from) < 5)
        return ReplaceString(to, "D", "");
    return to;
}

template <class Problem, class InvokeParams>
struct ProblemTensorTransposeDescriptor
{
    using ConstDescriptorGetter = const TensorDescriptor& (Problem::*)() const;

    ConstDescriptorGetter cdescriptor;
    TensorDescriptor InvokeParams::*rt_descriptor;

    ConstData_t InvokeParams::*as_input = nullptr;
    Data_t InvokeParams::*as_output     = nullptr;

    const char* to;
    bool is_input;

    template <class Problem_> // to deal with constParameter invalid warning
    inline void Transpose(const Problem& src, Problem_& dest) const
    {
        const auto& desc_from = (src.*cdescriptor)();
        // Use const_cast on the copy (dest) only - this is safe because we're mutating a copy,
        // not the original problem. The copy is owned by the transposing solver and not shared.
        auto& desc_to = const_cast<TensorDescriptor&>((dest.*cdescriptor)());
        desc_to       = Transpose(desc_from);
    }

    inline void Transpose(const InvokeParams& src, InvokeParams& dest) const
    {
        const auto& desc_from = src.*rt_descriptor;
        auto& desc_to         = dest.*rt_descriptor;
        desc_to               = Transpose(desc_from);
    }

    inline TensorDescriptor Transpose(const TensorDescriptor& in) const
    {
        const auto labels    = tensor_layout_get_default(in.GetNumDims());
        auto derived_strides = std::vector<size_t>{};
        tensor_layout_to_strides(
            in.GetLengths(), labels, SyncLayoutDims(labels.c_str(), to), derived_strides);
        return {in.GetType(), in.GetLengths(), derived_strides};
    }
};

class ProblemTensorTransposeInvoke
{
public:
    template <class Problem, class InvokeParams>
    ProblemTensorTransposeInvoke(
        SegmentedGpuBuffer& allocator,
        const ProblemTensorTransposeDescriptor<Problem, InvokeParams>& descriptor,
        const Invoker& invoker_,
        const InvokeParams& invoke_params,
        InvokeParams& transposed_params)
        : invoker(invoker_)
    {
        // Transpose runtime tensor descriptor
        descriptor.Transpose(invoke_params, transposed_params);

        const auto& orig_descriptor       = invoke_params.*(descriptor.rt_descriptor);
        const auto& transposed_descriptor = transposed_params.*(descriptor.rt_descriptor);

        // Allocate subbuffer in the workspace
        const auto e_size      = get_data_size(transposed_descriptor.GetType());
        const auto buffer_size = transposed_descriptor.GetElementSpace() * e_size;
        buffer                 = allocator(buffer_size);

        if(descriptor.is_input)
            transposed_params.*(descriptor.as_input) = buffer.get();
        else
            transposed_params.*(descriptor.as_output) = buffer.get();

        if(!descriptor.is_input)
        {
            // Prepare output transpose invoker
            const auto& out = invoke_params.*(descriptor.as_output);

            transpose_params =
                TransposeInvokeParams{buffer.get(), out, transposed_descriptor, orig_descriptor};
            return;
        }

        // Transpose input tensor
        const auto& in = invoke_params.*(descriptor.as_input);

        transpose_params =
            TransposeInvokeParams{in, buffer.get(), orig_descriptor, transposed_descriptor};
    }

    void operator()(const Handle& handle) const
    {
        const auto time = handle.GetKernelTime();
        invoker(handle, transpose_params);
        handle.AccumKernelTime(time);
    }

private:
    miopen::shared<Data_t> buffer;
    Invoker invoker;
    AnyInvokeParams transpose_params;
};

class ProblemTensorTransposeGroup
{
public:
    template <class Problem, class InvokeParams>
    ProblemTensorTransposeGroup(
        const Handle& handle_,
        SegmentedGpuBuffer& allocator,
        const std::vector<
            std::tuple<ProblemTensorTransposeDescriptor<Problem, InvokeParams>, Invoker>>& inputs_,
        const std::vector<
            std::tuple<ProblemTensorTransposeDescriptor<Problem, InvokeParams>, Invoker>>& outputs_,
        const InvokeParams& invoke_params,
        InvokeParams& transposed_params)
        : handle(&handle_)
    {
        std::transform(
            inputs_.begin(), inputs_.end(), std::back_inserter(inputs), [&](auto&& params) {
                return ProblemTensorTransposeInvoke(allocator,
                                                    std::get<0>(params),
                                                    std::get<1>(params),
                                                    invoke_params,
                                                    transposed_params);
            });

        std::transform(
            outputs_.begin(), outputs_.end(), std::back_inserter(outputs), [&](auto&& params) {
                return ProblemTensorTransposeInvoke(allocator,
                                                    std::get<0>(params),
                                                    std::get<1>(params),
                                                    invoke_params,
                                                    transposed_params);
            });

        MIOPEN_LOG_I2("Executing the input transpose");
        for(const auto& transpose : inputs)
            transpose(*handle);
    }

    ProblemTensorTransposeGroup(ProblemTensorTransposeGroup&)             = delete;
    ProblemTensorTransposeGroup(ProblemTensorTransposeGroup&&)            = delete;
    ProblemTensorTransposeGroup& operator=(ProblemTensorTransposeGroup&)  = delete;
    ProblemTensorTransposeGroup& operator=(ProblemTensorTransposeGroup&&) = delete;

    void RunOutputs() const
    {
        MIOPEN_LOG_I2("Executing the output transpose");
        for(const auto& transpose : outputs)
            transpose(*handle);
    }

private:
    const Handle* handle;
    std::vector<ProblemTensorTransposeInvoke> inputs;
    std::vector<ProblemTensorTransposeInvoke> outputs;
};

struct PackedTransposeInvoker
{
    Invoker packed;
    UniversalTransposeSolver::Fallback universal;
    std::vector<std::size_t> in_strides;
    std::vector<std::size_t> out_strides;
    bool workspace_strides_match;

    void operator()(const Handle& handle, const AnyInvokeParams& any_params) const
    {
        const auto& params = any_params.CastTo<TransposeInvokeParams>();
        if(params.in_desc.GetStrides() == in_strides && params.out_desc.GetStrides() == out_strides)
            packed(handle, any_params);
        else
            universal.Prepare(handle, params.in_desc)(handle, any_params);
    }
};

template <class Problem, class InvokeParams>
struct TransposingInvoker
{
    using Copy = std::tuple<ProblemTensorTransposeDescriptor<Problem, InvokeParams>, Invoker>;

    Invoker inner;
    std::vector<Copy> inputs;
    std::vector<Copy> outputs;
    std::size_t inner_ws_size;
    InvokeParams (*convert_from_api)(const AnyInvokeParams&);
    AnyInvokeParams (*convert_for_inner)(const InvokeParams&);

    void Prepare(const Handle& handle, const Problem& problem) const
    {
        const auto prepare = [&](const auto& copies) {
            for(const auto& [desc, invoker] : copies)
            {
                const auto* packed = invoker.template target<PackedTransposeInvoker>();
                if(packed == nullptr)
                    continue;
                const auto& original = (problem.*(desc.cdescriptor))();
                // The workspace strides are derived from the tensor lengths. Only the
                // caller's strides can change when the invoker is reused.
                const auto& strides = desc.is_input ? packed->in_strides : packed->out_strides;
                if(!packed->workspace_strides_match || original.GetStrides() != strides)
                    packed->universal.Prepare(handle, original);
            }
        };
        prepare(inputs);
        prepare(outputs);
    }

    void operator()(const Handle& handle, const AnyInvokeParams& any_params) const
    {
        const auto invoke_params = convert_from_api(any_params);
        auto transposed_params   = invoke_params;

        handle.ResetKernelTime();

        // Allocate transpose buffers after the inner solver's workspace.
        SegmentedGpuBuffer allocator{handle, invoke_params.workspace, inner_ws_size};
        ProblemTensorTransposeGroup transpose_group{
            handle, allocator, inputs, outputs, invoke_params, transposed_params};

        MIOPEN_LOG_I2("Executing the inner solver invoker");
        const auto time = handle.GetKernelTime();
        inner(handle, convert_for_inner(transposed_params));
        handle.AccumKernelTime(time);
        // Lazy output preparation can throw; run only after a successful inner invocation.
        transpose_group.RunOutputs();
    }
};

/// Helper base that provides the correct GetSolution override based on whether
/// the solver Base is tunable or non-tunable. Tunable solvers have
/// GetSolution(ctx, problem, config) while non-tunable solvers have
/// GetSolution(ctx, problem). This class inherits from Base so that
/// TransposingSolver can inherit from it and get both Base and GetSolution.
template <class Derived,
          class Base,
          class Problem,
          class InvokeParams,
          class Inner,
          bool IsTunable = std::is_base_of<TunableSolverTrait, Base>::value>
struct TransposingSolverGetSolution;

// Forward declaration
template <class Derived, class Base, class Problem, class InvokeParams, class Inner>
struct TransposingSolver;

/// Non-tunable specialization: provides GetSolution(ctx, problem)
template <class Derived, class Base, class Problem, class InvokeParams, class Inner>
struct TransposingSolverGetSolution<Derived, Base, Problem, InvokeParams, Inner, false> : Base
{
    ConvSolution GetSolution(const ExecutionContext& ctx, const Problem& problem) const override
    {
        // Credit the wrapper (not the inner) in MIOPEN_PERFORMANCE_LOGS so the
        // perf-eval DB attribution is correct. The inner's own logging path
        // calls LogSolutionName with the inner's name; the override forces the
        // wrapper's name onto the emitted JSON record. The override is gated on
        // MIOPEN_PERFORMANCE_LOGS>0 inside its constructor, so the empty-string
        // path below pays only the env-var read in production builds.
        const auto wrapper_name =
            IsPerformanceLoggingEnabled() ? this->SolverDbId() : std::string{};
        const auto wrapper_id = wrapper_name.empty() ? 0 : miopen::solver::Id(wrapper_name).Value();
        ScopedSolverNameOverride name_override(wrapper_name, wrapper_id);

        auto transposed_problem = Derived::Transpose(problem);
        ConvSolution sln        = Inner{}.GetSolution(ctx, transposed_problem);
        return static_cast<const Derived*>(this)->WrapSolutionWithTranspose(
            ctx, problem, transposed_problem, std::move(sln));
    }
};

/// Tunable specialization: provides GetSolution(ctx, problem, config) and delegates
/// GetDefaultPerformanceConfig, IsValidPerformanceConfig, and Search to the inner solver.
template <class Derived, class Base, class Problem, class InvokeParams, class Inner>
struct TransposingSolverGetSolution<Derived, Base, Problem, InvokeParams, Inner, true> : Base
{
    using PerformanceConfigType = typename Inner::PerformanceConfigType;

    PerformanceConfigType GetDefaultPerformanceConfig(const ExecutionContext& ctx,
                                                      const Problem& problem) const override
    {
        auto transposed_problem = Derived::Transpose(problem);
        return Inner{}.GetDefaultPerformanceConfig(ctx, transposed_problem);
    }

    bool IsValidPerformanceConfig(const ExecutionContext& ctx,
                                  const Problem& problem,
                                  const PerformanceConfigType& config) const override
    {
        auto transposed_problem = Derived::Transpose(problem);
        return Inner{}.IsValidPerformanceConfig(ctx, transposed_problem, config);
    }

    PerformanceConfigType Search(const ExecutionContext& ctx,
                                 const Problem& problem,
                                 const AnyInvokeParams& invoke_ctx) const override
    {
        // Force the wrapper's name onto the per-config records emitted by the
        // inner solver's GenericSearch loop. Without this the perf log credits
        // the inner solver against the original (e.g. NCHW) problem key, which
        // a NHWC-only inner cannot actually serve at runtime. Gated on the env
        // var: in production builds we pay only the env-var read.
        const auto wrapper_name =
            IsPerformanceLoggingEnabled() ? this->SolverDbId() : std::string{};
        const auto wrapper_id = wrapper_name.empty() ? 0 : miopen::solver::Id(wrapper_name).Value();
        ScopedSolverNameOverride name_override(wrapper_name, wrapper_id);

        auto transposed_problem = Derived::Transpose(problem);
        return Inner{}.Search(ctx, transposed_problem, invoke_ctx);
    }

    ConvSolution GetSolution(const ExecutionContext& ctx,
                             const Problem& problem,
                             const PerformanceConfigType& config) const override
    {
        const auto wrapper_name =
            IsPerformanceLoggingEnabled() ? this->SolverDbId() : std::string{};
        const auto wrapper_id = wrapper_name.empty() ? 0 : miopen::solver::Id(wrapper_name).Value();
        ScopedSolverNameOverride name_override(wrapper_name, wrapper_id);

        auto transposed_problem = Derived::Transpose(problem);
        ConvSolution sln        = Inner{}.GetSolution(ctx, transposed_problem, config);
        return static_cast<const Derived*>(this)->WrapSolutionWithTranspose(
            ctx, problem, transposed_problem, std::move(sln));
    }
};

template <class Derived, class Base, class Problem, class InvokeParams, class Inner>
struct TransposingSolver : TransposingSolverGetSolution<Derived, Base, Problem, InvokeParams, Inner>
{
    // Allow the GetSolution helper to access Transpose and WrapSolutionWithTranspose
    friend struct TransposingSolverGetSolution<Derived,
                                               Base,
                                               Problem,
                                               InvokeParams,
                                               Inner,
                                               std::is_base_of<TunableSolverTrait, Base>::value>;

    using TransposeDescriptor = ProblemTensorTransposeDescriptor<Problem, InvokeParams>;

    /// TransposingSolver always needs workspace for transpose buffers.
    bool MayNeedWorkspace() const override { return true; }

    /// Convert from API invoke params to TransposingSolver invoke params.
    /// Override in derived class if API passes a different type than InvokeParams.
    /// Default: cast AnyInvokeParams directly to InvokeParams.
    static InvokeParams ConvertFromApiParams(const AnyInvokeParams& any_params)
    {
        return any_params.CastTo<InvokeParams>();
    }

    /// Convert invoke params for inner solver invocation.
    /// Override in derived class if inner solver expects a different params type.
    /// Default: return params as AnyInvokeParams (pass-through).
    static AnyInvokeParams ConvertForInnerSolver(const InvokeParams& params) { return params; }

    static std::vector<AnyTransposePseudoSolver> GetPackedTransposeSolvers()
    {
        return {BatchedNchw2NhwcTransposeSolver{},
                BatchedNhwc2NchwTransposeSolver{},
                BatchedNcdhw2NdhwcTransposeSolver{},
                BatchedNdhwc2NcdhwTransposeSolver{},
                TiledTransposeSolver<16, 16, 256>{},
                VectorizedTransposeSolver<4, 64>{},
                VectorizedTransposeSolver<2, 64>{}};
    }

    static const AnyTransposePseudoSolver*
    FindApplicableSolver(const TransposeProblem& problem,
                         const std::vector<AnyTransposePseudoSolver>& solvers)
    {
        for(const auto& solver : solvers)
        {
            if(solver->IsApplicable(problem))
                return &solver;
        }
        return nullptr;
    }

    // Check applicability for transposing solvers that wraps an inner solver
    bool IsApplicable(const ExecutionContext& ctx, const Problem& problem) const override
    {
        auto any_difference = false;

        for(auto transpose : Derived::GetTransposes(problem))
        {
            decltype(auto) descriptor = (problem.*(transpose.cdescriptor))();
            const auto layout         = descriptor.GetLayout_str();
            const auto to             = SyncLayoutDims(layout.c_str(), transpose.to);

            if(layout == to)
                continue;

            any_difference = true;
        }

        if(!any_difference)
        {
            MIOPEN_LOG_I("No layout difference detected for solver, skipping transpose");
            return false;
        }

        // Use Derived::Transpose to allow derived classes to override (CRTP pattern)
        const auto transposed_problem = Derived::Transpose(problem);

        const bool inner_applicable = Inner{}.IsApplicable(ctx, transposed_problem);

        return inner_applicable;
    }

    std::size_t GetWorkspaceSize(const ExecutionContext& ctx, const Problem& problem) const override
    {
        // Use Derived::Transpose to allow derived classes to override (CRTP pattern)
        const auto transposed_problem = Derived::Transpose(problem);

        // Calculate workspace needed by inner solver plus transpose buffers
        auto ws_size = Inner{}.GetWorkspaceSize(ctx, transposed_problem);
        for(const auto& transpose : Derived::GetTransposes(problem))
        {
            const auto& descriptor = (transposed_problem.*(transpose.cdescriptor))();
            const auto e_size      = get_data_size(descriptor.GetType());
            const auto tensor_size = descriptor.GetElementSpace() * e_size;
            ws_size += tensor_size;
        }
        return ws_size;
    }

    bool IsDynamic() const override
    {
        // Default for transposing solvers: not dynamic. A derived solver whose inner solver is
        // dynamic overrides this (see ConvWinogradNHWCTransposingBase).
        return false;
    }

    float GetWti(const ExecutionContext& ctx, const Problem& problem) const override
    {
        // Delegate to inner solver's GetWti() to ensure transposed solvers
        // are included in WTI fallback path when TunaNet doesn't predict them
        const auto transposed_problem = Derived::Transpose(problem);
        return Inner{}.GetWti(ctx, transposed_problem);
    }

    /// Wraps an inner solver's ConvSolution with transpose kernels.
    /// Called by the GetSolution helper specializations.
    ConvSolution WrapSolutionWithTranspose(const ExecutionContext& ctx,
                                           const Problem& problem,
                                           Problem& transposed_problem,
                                           ConvSolution sln) const
    {
        // NOLINTNEXTLINE (bugprone-unchecked-optional-access)
        auto old_factory             = sln.invoker_factory.value();
        const auto old_kernels_end   = sln.construction_params.size();
        const auto transpose_solvers = Derived::GetPackedTransposeSolvers();

        using TransposeFactory =
            std::function<Invoker(const std::vector<Kernel>&, std::size_t&, std::size_t*)>;
        std::vector<std::pair<TransposeDescriptor, TransposeFactory>> transpose_factories;
        std::vector<KernelInfo> optional_kernels;
        std::optional<std::size_t> first_packed_kernel;

        for(auto transpose : Derived::GetTransposes(problem))
        {
            // For input transposes: use original problem's layout as source
            // For output transposes: use transposed problem's layout as source
            const auto& src_problem = transpose.is_input ? problem : transposed_problem;
            const auto& dst_problem = transpose.is_input ? transposed_problem : problem;

            const auto& src_descriptor = (src_problem.*(transpose.cdescriptor))();
            const auto& dst_descriptor = (dst_problem.*(transpose.cdescriptor))();

            const auto layout = src_descriptor.GetLayout_str();
            const auto to = SyncLayoutDims(layout.c_str(), dst_descriptor.GetLayout_str().c_str());

            if(layout == to)
            {
                MIOPEN_LOG_I("TransposingSolver: skipping - layout already matches target");
                continue;
            }

            const auto add_kernels = [](auto& manifest, const ConvSolution& transpose_sln) {
                manifest.insert(manifest.end(),
                                transpose_sln.construction_params.begin(),
                                transpose_sln.construction_params.end());
            };

            const auto transpose_problem = TransposeProblem{src_descriptor, layout.c_str(), to};
            const auto add_universal = [&](auto& manifest) {
                add_kernels(manifest, UniversalTransposeSolver{}.GetSolution(ctx, transpose_problem));
            };

            const auto take_universal = [](const std::vector<Kernel>& kernels, std::size_t& next) {
                if(kernels.size() - next < 2 ||
                   kernels[next].name != UniversalTransposeSolver::KernelName ||
                   kernels[next + 1].name != UniversalTransposeSolver::KernelName)
                    MIOPEN_THROW(miopenStatusInvalidValue, "Invalid universal transpose kernels");
                const auto begin = kernels.begin() + next;
                next += 2;
                return UniversalTransposeSolver::MakeInvoker({begin, begin + 2});
            };

            const auto labels = tensor_layout_get_default(src_descriptor.GetNumDims());
            if(!labels.empty() &&
               std::is_permutation(labels.begin(), labels.end(), layout.begin(), layout.end()) &&
               std::is_permutation(labels.begin(), labels.end(), to.begin(), to.end()))
            {
                const auto packed_src     = transpose_problem.GetPackedDescriptor(layout);
                const auto packed_problem = TransposeProblem{packed_src, layout.c_str(), to};
                if(const auto* solver = FindApplicableSolver(packed_problem, transpose_solvers))
                {
                    const auto packed_sln = (*solver)->GetSolution(ctx, packed_problem);
                    if(!packed_sln.invoker_factory)
                        MIOPEN_THROW(miopenStatusInternalError, "Missing packed transpose factory");

                    const auto packed_count = packed_sln.construction_params.size();
                    auto in_strides         = packed_src.GetStrides();
                    auto out_strides        = packed_problem.GetOutputDescriptor().GetStrides();
                    const bool in_match     = src_descriptor.GetStrides() == in_strides;
                    const bool out_match    = dst_descriptor.GetStrides() == out_strides;
                    const bool workspace_strides_match = transpose.is_input ? out_match : in_match;
                    const bool needs_fallback = !in_match || !out_match;
                    if(ctx.attach_strided_transpose_kernels && needs_fallback)
                        add_universal(optional_kernels);
                    if(!first_packed_kernel)
                        first_packed_kernel = sln.construction_params.size();
                    add_kernels(sln.construction_params, packed_sln);

                    transpose_factories.emplace_back(
                        transpose,
                        [packed_factory = packed_sln.invoker_factory.value(),
                         packed_count,
                         in_strides = std::move(in_strides),
                         out_strides = std::move(out_strides),
                         workspace_strides_match,
                         needs_fallback,
                         take_universal](const std::vector<Kernel>& kernels,
                                         std::size_t& next,
                                         std::size_t* next_optional) {
                            Invoker universal;
                            // Historical eager manifests placed each fallback before its packed
                            // counterpart. New manifests keep the original core prefix intact.
                            if(next < kernels.size() &&
                               kernels[next].name == UniversalTransposeSolver::KernelName)
                                universal = take_universal(kernels, next);
                            else if(next_optional != nullptr && needs_fallback)
                                universal = take_universal(kernels, *next_optional);
                            if(kernels.size() - next < packed_count)
                                MIOPEN_THROW(miopenStatusInvalidValue,
                                             "Missing packed transpose kernels");
                            const auto begin = kernels.begin() + next;
                            next += packed_count;
                            return PackedTransposeInvoker{
                                packed_factory({begin, begin + packed_count}),
                                UniversalTransposeSolver::Fallback{std::move(universal)},
                                in_strides,
                                out_strides,
                                workspace_strides_match};
                        });
                    continue;
                }
            }
            add_universal(sln.construction_params);
            transpose_factories.emplace_back(
                transpose, [take_universal](const auto& kernels, auto& next, auto*) {
                    return take_universal(kernels, next);
                });
        }

        if(transpose_factories.empty())
            return sln;

        // Keep name and position of every core kernel stable for older lazy readers. The tail
        // follows transpose order from the saved problem, independent of runtime overrides.
        const auto core_end = sln.construction_params.size();
        sln.construction_params.insert(sln.construction_params.end(),
                                       std::make_move_iterator(optional_kernels.begin()),
                                       std::make_move_iterator(optional_kernels.end()));

        // Inner solver workspace is used as the starting offset for SegmentedGpuBuffer.
        // The allocator carves out transpose buffers starting after the inner solver's region.
        // Total workspace (inner + transpose) is reported via sln.workspace_sz so the caller
        // allocates enough memory for both.
        const auto inner_ws_size = Inner{}.GetWorkspaceSize(ctx, transposed_problem);
        const auto total_ws_size = this->GetWorkspaceSize(ctx, problem);
        sln.invoker_factory =
            [old_factory,
             old_kernels_end,
             transpose_factories,
             inner_ws_size,
             first_packed_kernel,
             core_end](const std::vector<Kernel>& kernels) {
                if(kernels.size() < core_end)
                    MIOPEN_THROW(miopenStatusInvalidValue, "Missing core solution kernels");
                const bool legacy_eager =
                    first_packed_kernel &&
                    kernels[*first_packed_kernel].name == UniversalTransposeSolver::KernelName;
                auto next_optional = core_end;
                auto* optional_cursor =
                    !legacy_eager && kernels.size() > core_end ? &next_optional : nullptr;
                using Wrapper = TransposingInvoker<Problem, InvokeParams>;
                std::vector<typename Wrapper::Copy> inputs, outputs;
                auto next = old_kernels_end;
                for(const auto& [transpose, factory] : transpose_factories)
                    (transpose.is_input ? inputs : outputs)
                        .emplace_back(transpose, factory(kernels, next, optional_cursor));
                if(next != (legacy_eager ? kernels.size() : core_end) ||
                   (!legacy_eager && next_optional != kernels.size()))
                    MIOPEN_THROW(miopenStatusInvalidValue, "Unexpected transpose kernels");

                return Wrapper{old_factory({kernels.begin(), kernels.begin() + old_kernels_end}),
                               std::move(inputs),
                               std::move(outputs),
                               inner_ws_size,
                               Derived::ConvertFromApiParams,
                               Derived::ConvertForInnerSolver};
            };

        sln.workspace_sz = total_ws_size;

        return sln;
    }

protected:
    inline static Problem Transpose(const Problem& problem)
    {
        auto transposed_problem = problem;
        for(const auto& transpose : Derived::GetTransposes(problem))
            transpose.Transpose(problem, transposed_problem);
        return transposed_problem;
    }
};

} // namespace solver
} // namespace miopen
