// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

namespace hipdnn_test_sdk::detail
{
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::fp4_e2m1;
using hipdnn_data_sdk::types::fp6_e2m3;
using hipdnn_data_sdk::types::fp6_e3m2;
using hipdnn_data_sdk::types::fp8_e4m3;
using hipdnn_data_sdk::types::fp8_e5m2;
using hipdnn_data_sdk::types::fp8_e8m0;
using hipdnn_data_sdk::types::half;

// Type trait to validate tensor types (arithmetic types + half + bfloat16 + fp8 types)
template <typename T>
constexpr bool IS_VALID_TENSOR_TYPE_V = std::disjunction_v<std::is_arithmetic<T>,
                                                           std::is_same<T, half>,
                                                           std::is_same<T, bfloat16>,
                                                           std::is_same<T, fp4_e2m1>,
                                                           std::is_same<T, fp6_e2m3>,
                                                           std::is_same<T, fp6_e3m2>,
                                                           std::is_same<T, fp8_e4m3>,
                                                           std::is_same<T, fp8_e5m2>,
                                                           std::is_same<T, fp8_e8m0>>;

/**
 * @brief Safely convert between types while avoiding implicit precision loss warnings
 *
 * This function handles type conversions that may trigger compiler warnings about
 * implicit precision loss, particularly when converting from double to bfloat16
 * or half. It makes the conversion path explicit to eliminate warnings.
 *
 * @tparam TargetType The type to convert to
 * @tparam SourceType The type to convert from
 * @param value The value to convert
 * @return The converted value
 */
template <typename TargetType, typename SourceType>
inline TargetType safeConvert(const SourceType& value)
{
    if constexpr(std::is_same_v<TargetType, bfloat16> || std::is_same_v<TargetType, half>)
    {
        // For bfloat16/half, explicitly convert through float to avoid precision warnings
        // These types lack direct constructors from double, only from float
        return static_cast<TargetType>(static_cast<float>(value));
    }
    else if constexpr(std::is_same_v<TargetType, fp4_e2m1> || std::is_same_v<TargetType, fp6_e2m3>
                      || std::is_same_v<TargetType, fp6_e3m2>
                      || std::is_same_v<TargetType, fp8_e4m3>
                      || std::is_same_v<TargetType, fp8_e5m2>
                      || std::is_same_v<TargetType, fp8_e8m0>)
    {
        // For FP8 types, convert through float
        return TargetType(static_cast<float>(value));
    }
    else
    {
        // For all other types, direct cast is fine
        return static_cast<TargetType>(value);
    }
}

/**
 * @brief Safely cast test values with range validation.
 *
 * This helper validates source values against the representable range of
 * TargetType and throws if out-of-range (or non-finite for floating-like sources).
 *
 * @tparam TargetType The type to cast to
 * @tparam SourceType The type to cast from
 * @param value The value to cast
 * @return The safely cast value
 */
template <typename TargetType, typename SourceType>
inline TargetType safeTestTypeCast(SourceType value)
{
    static_assert(std::numeric_limits<std::remove_cv_t<SourceType>>::is_specialized,
                  "safeTestTypeCast: SourceType must define numeric_limits");
    static_assert(std::numeric_limits<std::remove_cv_t<TargetType>>::is_specialized,
                  "safeTestTypeCast: TargetType must define numeric_limits");

    const auto src = safeConvert<double>(value);

    // If SourceType is not integral, treat it as floating-like and reject NaN/Inf.
    if constexpr(!std::is_integral_v<std::remove_cv_t<SourceType>>)
    {
        if(!std::isfinite(src))
        {
            throw std::out_of_range("safeTestTypeCast: non-finite source value");
        }
    }

    const auto lo = safeConvert<double>(std::numeric_limits<TargetType>::lowest());
    const auto hi = safeConvert<double>(std::numeric_limits<TargetType>::max());
    if(src < lo || src > hi)
    {
        throw std::out_of_range("safeTestTypeCast: value out of representable range");
    }

    return safeConvert<TargetType>(src);
}

struct JoinableThread : std::thread
{
    template <typename... Xs>
    JoinableThread(Xs&&... xs)
        : std::thread(std::forward<Xs>(xs)...)
    {
    }

    JoinableThread(JoinableThread&&) = default;
    JoinableThread& operator=(JoinableThread&&) = default;

    ~JoinableThread()
    {
        if(this->joinable())
        {
            this->join();
        }
    }
};

template <typename F, typename T, std::size_t... Is>
auto callFuncUnpackArgsImpl(F f, T args, [[maybe_unused]] std::index_sequence<Is...> sequence)
{
    return f(std::get<Is>(args)...);
}

template <typename F, typename T>
auto callFuncUnpackArgs(F f, T args)
{
    constexpr std::size_t N = std::tuple_size<T>{};
    return callFuncUnpackArgsImpl(f, args, std::make_index_sequence<N>{});
}

/**
 * @brief Row-major decomposition of a flat work index, plus the split of that work
 * across threads. Shared by the parallel tensor functors below.
 */
struct ParallelTensorRange
{
    std::vector<std::size_t> lengths;
    std::vector<std::size_t> strides;
    std::size_t totalElements{1};

    explicit ParallelTensorRange(const std::vector<int64_t>& dimensions)
        : lengths(dimensions.begin(), dimensions.end())
        , strides(dimensions.size())
    {
        if(lengths.empty())
        {
            totalElements = 0;
            return;
        }

        auto generatedStrides = hipdnn_data_sdk::utilities::generateStrides(dimensions);
        strides.assign(generatedStrides.begin(), generatedStrides.end());
        totalElements = strides[0] * lengths[0];
    }

    void fillNdIndices(std::size_t i, std::vector<int64_t>& indices) const
    {
        indices.resize(lengths.size());

        for(std::size_t idim = 0; idim < lengths.size(); ++idim)
        {
            indices[idim] = static_cast<int64_t>(i / strides[idim]);
            i -= static_cast<std::size_t>(indices[idim]) * strides[idim];
        }
    }

    /**
     * @brief Runs `body(workBegin, workEnd)` once per thread over disjoint work ranges.
     *
     * Every thread is joined before this returns, so `body` may capture by reference.
     */
    template <typename Body>
    void runChunked(std::size_t numThreads, const Body& body) const
    {
        if(totalElements == 0)
        {
            return;
        }
        numThreads = std::min(totalElements, std::max<std::size_t>(1, numThreads));

        const std::size_t workPerThread = (totalElements + numThreads - 1) / numThreads;

        std::vector<JoinableThread> threads(numThreads);

        for(std::size_t threadIdx = 0; threadIdx < numThreads; ++threadIdx)
        {
            const std::size_t workBegin = threadIdx * workPerThread;
            const std::size_t workEnd = std::min((threadIdx + 1) * workPerThread, totalElements);

            threads[threadIdx]
                = JoinableThread([&body, workBegin, workEnd] { body(workBegin, workEnd); });
        }
    }

    /**
     * @brief Calls `func(scratch, indices)` for every position of the index space, in
     * parallel.
     *
     * Each worker thread owns one default-constructed `Scratch` and one index buffer for
     * its whole work range. fillNdIndices rewrites the buffer before every call, so the
     * callee may modify it. A callee returning `bool` stops its own thread early when it
     * returns false.
     */
    template <typename Scratch, typename F>
    void forEachIndex(std::size_t numThreads, const F& func) const
    {
        static_assert(std::is_default_constructible_v<Scratch>,
                      "Scratch must be default constructible; one is created per worker thread");

        runChunked(numThreads, [this, &func](std::size_t workBegin, std::size_t workEnd) {
            Scratch scratch;
            std::vector<int64_t> indices;

            for(std::size_t workIdx = workBegin; workIdx < workEnd; ++workIdx)
            {
                fillNdIndices(workIdx, indices);

                // Probed with the call-site argument types - non-const lvalues. Probing an
                // rvalue or a `const&` misses a callee taking `std::vector<int64_t>&`, which
                // would then bind fine at the call below and have its bool silently dropped.
                if constexpr(std::is_invocable_r_v<bool, const F&, Scratch&, std::vector<int64_t>&>)
                {
                    if(!func(scratch, indices))
                    {
                        return;
                    }
                }
                else
                {
                    func(scratch, indices);
                }
            }
        });
    }
};

/// Scratch for callees that need none.
struct NoScratch
{
};

/**
 * @brief Runs a functor over every position of an index space, in parallel.
 *
 * The callee is invoked as `func(indices)`. A functor returning `bool` stops its own
 * thread early when it returns false.
 */
template <typename F>
struct ParallelTensorFunctorDynamic : ParallelTensorRange
{
    F func;

    ParallelTensorFunctorDynamic(F f, const std::vector<int64_t>& dimensions)
        : ParallelTensorRange(dimensions)
        , func(f)
    {
    }

    void operator()(std::size_t numThreads = 1) const
    {
        forEachIndex<NoScratch>(
            numThreads, [this](NoScratch&, std::vector<int64_t>& indices) -> decltype(auto) {
                return func(indices);
            });
    }
};

/**
 * @brief Runs a functor over every position of an index space, in parallel, handing each
 * worker thread its own `Scratch`.
 *
 * The scratch is constructed once per thread and reused for every work item that thread
 * handles: the lifetime of a buffer the callee rebuilds per work item but must not
 * reallocate per work item, such as a ConvolutionWindow.
 *
 * The callee is invoked as `func(scratch, indices)`.
 */
template <typename Scratch, typename F>
struct ParallelTensorFunctorWithScratch : ParallelTensorRange
{
    F func;

    ParallelTensorFunctorWithScratch(F f, const std::vector<int64_t>& dimensions)
        : ParallelTensorRange(dimensions)
        , func(f)
    {
    }

    void operator()(std::size_t numThreads = 1) const
    {
        forEachIndex<Scratch>(numThreads, func);
    }
};

/**
 * @brief The valid taps of a convolution window, as flat offset pairs.
 *
 * Each spatial dimension maps a window index to a source index independently, and
 * independently decides that the tap has no source element - it lands in padding, or
 * (for dgrad) is not stride-aligned. `build()` therefore resolves the valid taps of each
 * dimension separately, and the window is their row-major cartesian product. A consumer
 * that revisits the window `expand()`s the product into a list; one whose window spans a
 * whole tensor walks it with `forEachTap()` instead, which holds no product.
 *
 * Contracts:
 * - Not thread safe. One instance per concurrent user; obtain one from
 *   ParallelTensorFunctorWithScratch rather than sharing or making it `static`.
 * - Buffers are reused across rebuilds, so a reused instance stops allocating once it
 *   has seen its largest window.
 * - `build()` invalidates the reference returned by any prior `expand()`.
 * - `expand()` and `forEachTap()` both produce the taps in row-major window order.
 *   Convolution accumulates in tap order, so this ordering is part of the numerical
 *   contract, not an implementation detail.
 */
class ConvolutionWindow
{
public:
    struct Tap
    {
        int64_t windowOffset; ///< flat offset into the tensor being walked
        int64_t sourceOffset; ///< flat offset into the tensor being sampled
    };

    /**
     * @brief Resolves the valid taps of every spatial dimension for one window position.
     *
     * @param nDims Number of spatial dimensions.
     * @param extents Window extent per spatial dimension.
     * @param windowStrides Strides of the walked tensor, spatial dimensions only.
     * @param sourceStrides Strides of the sampled tensor, spatial dimensions only.
     * @param mapIndex `(dim, windowIndex) -> sourceIndex`, negative when the tap
     *        has no source element.
     */
    template <typename MapIndex>
    void build(std::size_t nDims,
               const int64_t* extents,
               const int64_t* windowStrides,
               const int64_t* sourceStrides,
               MapIndex&& mapIndex)
    {
        _dimTaps.clear();
        _dimEnds.clear();

        for(std::size_t dim = 0; dim < nDims; ++dim)
        {
            for(int64_t windowIndex = 0; windowIndex < extents[dim]; ++windowIndex)
            {
                const int64_t sourceIndex = mapIndex(dim, windowIndex);
                if(sourceIndex >= 0)
                {
                    _dimTaps.push_back(
                        Tap{windowIndex * windowStrides[dim], sourceIndex * sourceStrides[dim]});
                }
            }
            _dimEnds.push_back(_dimTaps.size());
        }
    }

    /**
     * @brief The whole window as a list, one Tap per valid window position.
     *
     * The list grows with the window, so use it where the window is the kernel's extent.
     */
    const std::vector<Tap>& expand()
    {
        _taps.assign(1, Tap{0, 0});

        for(std::size_t dim = 0; dim < _dimEnds.size(); ++dim)
        {
            // Prefixes outer, this dimension inner: keeps the product in row-major order.
            _scratch.clear();
            for(const auto& prefix : _taps)
            {
                for(std::size_t i = dimBegin(dim); i < _dimEnds[dim]; ++i)
                {
                    _scratch.push_back(Tap{prefix.windowOffset + _dimTaps[i].windowOffset,
                                           prefix.sourceOffset + _dimTaps[i].sourceOffset});
                }
            }
            _taps.swap(_scratch);
        }

        return _taps;
    }

    /**
     * @brief Calls `visit(tap)` for every tap, in the same order as `expand()`.
     *
     * Holds one cursor per dimension rather than the product, so memory stays bounded by
     * the sum of the extents where the window spans a whole tensor.
     */
    template <typename Visit>
    void forEachTap(Visit&& visit)
    {
        const std::size_t nDims = _dimEnds.size();
        if(nDims == 0)
        {
            visit(Tap{0, 0});
            return;
        }
        for(std::size_t dim = 0; dim < nDims; ++dim)
        {
            if(dimBegin(dim) == _dimEnds[dim])
            {
                return;
            }
        }

        // An odometer over the outer dimensions; the innermost is walked directly.
        const std::size_t inner = nDims - 1;
        _cursor.resize(inner);
        for(std::size_t dim = 0; dim < inner; ++dim)
        {
            _cursor[dim] = dimBegin(dim);
        }

        do
        {
            Tap prefix{0, 0};
            for(std::size_t dim = 0; dim < inner; ++dim)
            {
                prefix.windowOffset += _dimTaps[_cursor[dim]].windowOffset;
                prefix.sourceOffset += _dimTaps[_cursor[dim]].sourceOffset;
            }

            for(std::size_t i = dimBegin(inner); i < _dimEnds[inner]; ++i)
            {
                visit(Tap{prefix.windowOffset + _dimTaps[i].windowOffset,
                          prefix.sourceOffset + _dimTaps[i].sourceOffset});
            }
        } while(advanceCursor());
    }

private:
    std::size_t dimBegin(std::size_t dim) const
    {
        return dim == 0 ? 0 : _dimEnds[dim - 1];
    }

    // Steps the outer-dimension odometer, last dimension fastest. Returns false once
    // every combination has been visited.
    bool advanceCursor()
    {
        for(std::size_t dim = _cursor.size(); dim-- > 0;)
        {
            if(++_cursor[dim] < _dimEnds[dim])
            {
                return true;
            }
            _cursor[dim] = dimBegin(dim);
        }

        return false;
    }

    std::vector<Tap> _dimTaps; ///< valid taps of every dimension, dimension-major
    std::vector<std::size_t> _dimEnds; ///< end of each dimension's run in _dimTaps
    std::vector<std::size_t> _cursor; ///< forEachTap position in each outer dimension
    std::vector<Tap> _taps;
    std::vector<Tap> _scratch;
};

/**
 * @brief Row-major flat offsets for a dense walk of `extents` against `strides`.
 *
 * Entry i is the offset of the i-th row-major position of the walk. `strides` must have
 * `extents.size()` entries. A zero stride is meaningful, and is how a broadcast axis
 * contributes nothing to the address.
 */
inline std::vector<int64_t> buildDenseOffsets(const std::vector<int64_t>& extents,
                                              const int64_t* strides)
{
    std::vector<int64_t> offsets{0};
    std::vector<int64_t> scratch;

    for(std::size_t dim = 0; dim < extents.size(); ++dim)
    {
        scratch.clear();
        scratch.reserve(offsets.size() * static_cast<std::size_t>(extents[dim]));

        // Prefixes outer, this dimension inner: keeps the product in row-major order.
        for(const auto prefix : offsets)
        {
            for(int64_t index = 0; index < extents[dim]; ++index)
            {
                scratch.push_back(prefix + (index * strides[dim]));
            }
        }

        offsets.swap(scratch);
    }

    return offsets;
}

/// Flat offset of the first `count` entries of `indices` against `strides`.
inline int64_t flatOffset(const int64_t* indices, const int64_t* strides, std::size_t count)
{
    int64_t offset = 0;
    for(std::size_t dim = 0; dim < count; ++dim)
    {
        offset += indices[dim] * strides[dim];
    }

    return offset;
}

template <typename F>
auto makeParallelTensorFunctor(F f, const std::vector<int64_t>& dimensions)
{
    return ParallelTensorFunctorDynamic<F>(f, dimensions);
}

/// Companion to makeParallelTensorFunctor for callees that need per-thread scratch.
/// `Scratch` is explicit; `F` is deduced. The callee takes `(Scratch&, indices)`.
template <typename Scratch, typename F>
auto makeParallelTensorFunctorWithScratch(F f, const std::vector<int64_t>& dimensions)
{
    return ParallelTensorFunctorWithScratch<Scratch, F>(f, dimensions);
}

/**
 * @brief Reject a ragged tensor with a message identifying which argument it was.
 *
 * The CPU references address memory through hoisted base pointers and strides, which
 * is the dense layout only; a ragged tensor rebases every batch at its own offset.
 *
 * @param tensor The tensor to check.
 * @param errorPrefix Prefix identifying the calling CPU reference (e.g. "MyOp: ").
 * @param name The argument name to report if the tensor is ragged.
 */
inline void validateNoRaggedTensor(const hipdnn_data_sdk::utilities::ITensor& tensor,
                                   const std::string& errorPrefix,
                                   const char* name)
{
    if(tensor.raggedIterationInfo().has_value())
    {
        throw std::runtime_error(errorPrefix + "ragged " + name + " tensor is not supported");
    }
}

/// Overload for an optional argument; a null tensor passes.
inline void validateNoRaggedTensor(const hipdnn_data_sdk::utilities::ITensor* tensor,
                                   const std::string& errorPrefix,
                                   const char* name)
{
    if(tensor != nullptr)
    {
        validateNoRaggedTensor(*tensor, errorPrefix, name);
    }
}

/**
 * @brief Allocation-free element access to a host tensor addressed as [b, h, s, d].
 *
 * Built once on the calling thread: it fetches the host pointer (read-only for a const element
 * type, so an input keeps the read-only migration of `getHostValue`), copies strides 1-3, and
 * resolves each batch's base through `ITensor::getIndex(b)`, which honours a ragged tensor's
 * per-batch origins. `at()` is then plain arithmetic, safe to call from worker threads, and
 * addresses the same element as `getHostValue({b, h, s, d})`.
 *
 * A batch with no elements (a zero-length ragged batch, or a tensor with an empty dim) has no
 * addressable base and must not be accessed.
 *
 * @tparam T Element type; `const` for an operand that is only read.
 */
template <typename T>
class HostTensorAccessor
{
public:
    using ValueType = std::remove_const_t<T>;
    using TensorType = std::conditional_t<std::is_const_v<T>,
                                          const hipdnn_data_sdk::utilities::TensorBase<ValueType>,
                                          hipdnn_data_sdk::utilities::TensorBase<ValueType>>;

    static constexpr std::size_t RANK = 4;

    /// A rank-4 tensor, indexed by its own dims.
    explicit HostTensorAccessor(TensorType& tensor)
        : HostTensorAccessor(tensor, nullptr)
    {
    }

    /// A rank 1-4 tensor right-aligned to `target` ([B, H, S, D]): a missing leading dim or a
    /// dim of size 1 always reads index 0. Throws std::invalid_argument for a ragged tensor, a
    /// negative target dim, or a tensor dim that is neither the target's nor 1.
    static HostTensorAccessor broadcastTo(TensorType& tensor,
                                          const std::array<int64_t, RANK>& target)
    {
        return HostTensorAccessor(tensor, &target);
    }

    T& at(int64_t b, int64_t h, int64_t s, int64_t d) const
    {
        return _data[_batchBases[static_cast<std::size_t>(b)] + (h * _strides[0])
                     + (s * _strides[1]) + (d * _strides[2])];
    }

private:
    HostTensorAccessor(TensorType& tensor, const std::array<int64_t, RANK>* target)
    {
        const auto& dims = tensor.dims();
        const auto& strides = tensor.strides();
        const auto rank = dims.size();
        if(target == nullptr ? rank != RANK : (rank < 1 || rank > RANK))
        {
            throw std::invalid_argument("HostTensorAccessor: unsupported tensor rank "
                                        + std::to_string(rank));
        }

        // Tensor axis i sits at axis (missing + i) of [b, h, s, d].
        const std::size_t missing = RANK - rank;
        if(target != nullptr)
        {
            validateBroadcast(tensor, *target, missing);
        }
        [[maybe_unused]] std::array<int64_t, RANK> extents = {1, 1, 1, 1};
        for(std::size_t axis = std::max<std::size_t>(missing, 1); axis < RANK; ++axis)
        {
            const auto i = axis - missing;
            if(target != nullptr && dims[i] == 1)
            {
                continue;
            }
            _strides[axis - 1] = strides[i];
            extents[axis] = target != nullptr ? (*target)[axis] : dims[i];
        }

        // A broadcast batch reads tensor batch 0; a tensor with no batch axis has base 0.
        const auto batch = target != nullptr ? (*target)[0] : dims[0];
        const bool batchBroadcast = missing > 0 || (target != nullptr && dims[0] == 1);
        const auto ragged = tensor.raggedIterationInfo();
        const auto isEmptyBatch = [&](int64_t source) {
            return tensor.elementCount() == 0
                   || (ragged.has_value()
                       && ragged->lengths[static_cast<std::size_t>(source)] == 0);
        };
        _batchBases.assign(static_cast<std::size_t>(batch), 0);
        for(int64_t b = 0; b < batch && missing == 0; ++b)
        {
            const auto source = batchBroadcast ? 0 : b;
            if(!isEmptyBatch(source))
            {
                _batchBases[static_cast<std::size_t>(b)] = tensor.getIndex(source);
            }
        }

        _data = tensor.memory().hostData();

#ifndef NDEBUG
        // Every offset at() can form must lie inside the tensor's element space.
        for(int64_t b = 0; b < batch; ++b)
        {
            const auto source = batchBroadcast ? 0 : b;
            if(isEmptyBatch(source))
            {
                continue;
            }
            auto minOffset = _batchBases[static_cast<std::size_t>(b)];
            auto maxOffset = minOffset;
            for(std::size_t axis = 1; axis < RANK; ++axis)
            {
                auto extent = extents[axis];
                if(ragged.has_value() && missing == 0 && static_cast<int>(axis) == ragged->seqAxis)
                {
                    extent = ragged->lengths[static_cast<std::size_t>(source)];
                }
                const auto span = (extent - 1) * _strides[axis - 1];
                minOffset += std::min<int64_t>(0, span);
                maxOffset += std::max<int64_t>(0, span);
            }
            if(minOffset < 0 || static_cast<std::size_t>(maxOffset) >= tensor.elementSpace())
            {
                const auto offset = minOffset < 0 ? minOffset : maxOffset;
                throw std::out_of_range("HostTensorAccessor: offset " + std::to_string(offset)
                                        + " is out of range for tensor with "
                                        + std::to_string(tensor.elementSpace()) + " elements");
            }
        }
#endif
    }

    /// A broadcast source is dense, every target dim is non-negative, and each tensor dim,
    /// right-aligned to `target`, equals the target dim or is 1.
    static void validateBroadcast(const TensorType& tensor,
                                  const std::array<int64_t, RANK>& target,
                                  std::size_t missing)
    {
        if(tensor.raggedIterationInfo().has_value())
        {
            throw std::invalid_argument("HostTensorAccessor: a ragged tensor cannot be broadcast");
        }
        for(std::size_t axis = 0; axis < RANK; ++axis)
        {
            if(target[axis] < 0)
            {
                throw std::invalid_argument("HostTensorAccessor: broadcast target dim "
                                            + std::to_string(axis) + " is negative ("
                                            + std::to_string(target[axis]) + ")");
            }
        }
        const auto& dims = tensor.dims();
        for(std::size_t i = 0; i < dims.size(); ++i)
        {
            const auto want = target[missing + i];
            if(dims[i] != want && dims[i] != 1)
            {
                throw std::invalid_argument("HostTensorAccessor: tensor dim " + std::to_string(i)
                                            + " (" + std::to_string(dims[i])
                                            + ") is neither the broadcast target ("
                                            + std::to_string(want) + ") nor 1");
            }
        }
    }

    T* _data = nullptr;
    std::vector<int64_t> _batchBases;
    std::array<int64_t, RANK - 1> _strides = {0, 0, 0};
};

/// A read-only accessor for an optional operand; empty for a null tensor.
template <typename T>
std::optional<HostTensorAccessor<const T>>
    makeOptionalReader(const hipdnn_data_sdk::utilities::TensorBase<T>* tensor)
{
    if(tensor == nullptr)
    {
        return std::nullopt;
    }
    return HostTensorAccessor<const T>(*tensor);
}

/// A writable accessor for an optional output; empty for a null tensor.
template <typename T>
std::optional<HostTensorAccessor<T>>
    makeOptionalWriter(hipdnn_data_sdk::utilities::TensorBase<T>* tensor)
{
    if(tensor == nullptr)
    {
        return std::nullopt;
    }
    return HostTensorAccessor<T>(*tensor);
}

} // namespace hipdnn_test_sdk::detail
