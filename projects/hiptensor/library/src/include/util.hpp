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
#include <numeric>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <ck/utility/data_type.hpp>
#include <ck/utility/tuple.hpp>

#include "data_types.hpp"
#include "hiptensor/internal/types.hpp"
#include "logger.hpp"
#include "platform.hpp"

namespace hiptensor
{
    template <typename intT1,
              class = typename std::enable_if<std::is_integral<intT1>::value>::type,
              typename intT2,
              class = typename std::enable_if<std::is_integral<intT2>::value>::type>
    static constexpr intT1 ceilDiv(const intT1 numerator, const intT2 divisor)
    {
        return (numerator + divisor - 1) / divisor;
    }

    template <typename T>
    static inline std::vector<T> stridesFromLengths(std::vector<T> const& lengths,
                                                    bool                  col_major = true)
    {
        if(lengths.empty())
        {
            return lengths;
        }

        // Re-construct strides from lengths, assuming packed.
        std::vector<T> strides(lengths.size(), 1);
        if(!col_major)
        {
            strides.back() = 1;
            std::partial_sum(
                lengths.rbegin(), lengths.rend() - 1, strides.rbegin() + 1, std::multiplies<T>());
        }
        else
        {
            strides.front() = 1;
            std::partial_sum(
                lengths.begin(), lengths.end() - 1, strides.begin() + 1, std::multiplies<T>());
        }

        return strides;
    }

    // Get count of element of a tensor. Note that the count is 1 if the rank of tensor is 0.
    template <typename T>
    static inline T elementsFromLengths(std::vector<T> const& lengths)
    {
        return std::accumulate(lengths.begin(), lengths.end(), T{1}, std::multiplies<T>());
    }

    // Get the number of elements a tensor's lengths and strides can address: one past its
    // largest offset. This is the element count of the buffer that holds the tensor, which
    // exceeds elementsFromLengths when the strides are not packed. Returns 0 when any length is
    // 0, and the packed element count when lengths and strides disagree in size.
    template <typename T>
    static inline T elementSpaceFromLengthsAndStrides(std::vector<T> const& lengths,
                                                      std::vector<T> const& strides)
    {
        if(strides.size() != lengths.size())
        {
            return elementsFromLengths(lengths);
        }

        T space = 1;
        for(std::size_t i = 0; i < lengths.size(); i++)
        {
            if(lengths[i] == 0)
            {
                return 0;
            }
            space += (lengths[i] - 1) * strides[i];
        }
        return space;
    }

    // Whether the elements of a tensor fill one contiguous range of memory from its base: ordered
    // by stride, each mode of extent greater than one starts where the previous ones end. Packed
    // strides in any mode order are contiguous; padded strides, or strides that make elements
    // overlap (e.g. a zero stride), are not. Returns false when lengths and strides disagree in
    // size.
    template <typename T>
    static inline bool elementsAreContiguous(std::vector<T> const& lengths,
                                             std::vector<T> const& strides)
    {
        if(strides.size() != lengths.size())
        {
            return false;
        }

        std::vector<std::size_t> order(lengths.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(
            order.begin(), order.end(), [&](auto a, auto b) { return strides[a] < strides[b]; });

        T expected = 1;
        for(auto d : order)
        {
            if(lengths[d] == 1)
            {
                continue;
            }
            if(strides[d] != expected)
            {
                return false;
            }
            expected *= lengths[d];
        }
        return true;
    }

    // Tells whether an input tensor can share its buffer with the output. A kernel reads the input
    // while it writes the output, so each element must be read and written at the same offset, or
    // the input is overwritten before it is read.
    // True when every mode of the output has the same stride in the input. The stride of a mode of
    // extent 1 is not compared, because it moves no element. An input without modes takes the
    // output's modes in the output's order. False when modes, lengths and strides disagree in size.
    template <typename T>
    static inline bool hasSameLayout(std::vector<int32_t> const& modesIn,
                                     std::vector<T> const&       stridesIn,
                                     std::vector<int32_t> const& modesOut,
                                     std::vector<T> const&       lengthsOut,
                                     std::vector<T> const&       stridesOut)
    {
        auto const& modes = modesIn.empty() ? modesOut : modesIn;
        if(stridesIn.size() != modes.size() || stridesOut.size() != modesOut.size()
           || lengthsOut.size() != modesOut.size())
        {
            return false;
        }
        for(std::size_t i = 0; i < modesOut.size(); i++)
        {
            auto it = std::find(modes.cbegin(), modes.cend(), modesOut[i]);
            if(it == modes.cend())
            {
                return false;
            }
            if(lengthsOut[i] != 1 && stridesIn[std::distance(modes.cbegin(), it)] != stridesOut[i])
            {
                return false;
            }
        }
        return true;
    }

    // A mode as the log messages show it: a mode that is a printable character with the character
    // and its value ('m' (109)), any other mode with its value alone (4). Modes are often small
    // numbers, which print as control characters, or end the message for 0.
    inline std::string modeName(int32_t mode)
    {
        auto value = std::to_string(mode);
        if(mode > ' ' && mode < 0x7f)
        {
            return "'" + std::string(1, static_cast<char>(mode)) + "' (" + value + ")";
        }
        return value;
    }

    inline std::vector<std::size_t> getTensorLengths(const hiptensorTensorDescriptor_t desc)
    {
        return desc ? desc->mLengths : std::vector<std::size_t>{};
    }

    inline std::vector<std::size_t> getTensorStrides(const hiptensorTensorDescriptor_t desc)
    {
        return desc ? desc->mStrides : std::vector<std::size_t>{};
    }

    // Get the rank of a tensor based on its strides
    // Ex: a_ms_ks_lengths = [5, 6, 3, 4]
    //     a_ms_ks_strides = [1, 5, 30, 90] (col major)
    //                     = [72, 12, 4, 1] (row major)
    //                rank = 2
    //
    // Ex: a_ms_ks_lengths = [5, 6, 3, 1, 4, 3, 4, 2]
    //     a_ms_ks_strides = [1, 5, 30, 90, 90, 180, 540, 2160] (col major)
    //                     = [1728, 288, 96, 96, 24, 8, 2, 1]   (row major)
    //                rank = 4
    static inline uint32_t getRank(std::vector<std::size_t> const& a_ms_ks_strides)
    {
        return a_ms_ks_strides.size() / 2;
    }

    static std::vector<int32_t> findIndices(const std::vector<int32_t>& haystack,
                                            const std::vector<int32_t>& needles)
    {
        std::vector<int32_t> indices;

        for(auto needle : needles)
        {
            auto it = std::find(haystack.begin(), haystack.end(), needle);
            if(it != haystack.end())
            {
                indices.push_back(std::distance(haystack.begin(), it));
            }
        }
        return indices;
    }

    // Reorders `strides`, which are given in `modes` order, into `refModes` order, so that
    // entry i of the result is the stride of the mode `refModes[i]`. This lets a set of
    // tensors whose modes are ordered differently be indexed against one common iteration
    // space. A mode of `refModes` that `modes` does not carry gets stride 0, so that every
    // index along that mode maps to the same element and the tensor is broadcast along it.
    // An empty return means `modes` and `strides` disagree in length, which the caller must
    // treat as an unsupported layout.
    template <typename T>
    std::vector<T> alignStridesToModes(std::vector<int32_t> const& refModes,
                                       std::vector<int32_t> const& modes,
                                       std::vector<T> const&       strides)
    {
        if(modes.size() != strides.size())
        {
            return {};
        }

        std::vector<T> aligned;
        aligned.reserve(refModes.size());
        for(auto mode : refModes)
        {
            auto it = std::find(modes.cbegin(), modes.cend(), mode);
            aligned.push_back(it == modes.cend() ? T{0}
                                                 : strides[std::distance(modes.cbegin(), it)]);
        }
        return aligned;
    }

    inline void printErrorMessage(hiptensor::Logger& logger,
                                  hiptensorStatus_t  errorCode,
                                  const std::string& paramName)
    {
        char msg[512];
        snprintf(msg,
                 sizeof(msg),
                 "Initialization Error : %s = nullptr (%s)",
                 paramName.c_str(),
                 hiptensorGetErrorString(errorCode));
        logger.logError("hiptensorPermute", msg);
    };

    // The operator applied to a single operand must be a unary operator. Anything else, including
    // a binary operator or a value outside hiptensorOperator_t, is rejected with
    // HIPTENSOR_STATUS_INVALID_VALUE.
    inline hiptensorStatus_t
        checkUnaryOperator(char const* apiFuncName, hiptensorOperator_t op, char const* opName)
    {
        if(isUnaryOperator(op))
        {
            return HIPTENSOR_STATUS_SUCCESS;
        }

        char msg[256];
        snprintf(msg,
                 sizeof(msg),
                 "%s (%s, %d) is not a unary operator",
                 opName,
                 opTypeToString(op).c_str(),
                 static_cast<int>(op));
        Logger::instance()->logError(apiFuncName, msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }

    // The operator that combines two operands must be HIPTENSOR_OP_ADD, HIPTENSOR_OP_MUL,
    // HIPTENSOR_OP_MAX or HIPTENSOR_OP_MIN. Anything else is rejected with
    // HIPTENSOR_STATUS_INVALID_VALUE.
    inline hiptensorStatus_t
        checkBinaryOperator(char const* apiFuncName, hiptensorOperator_t op, char const* opName)
    {
        if(isBinaryOperator(op))
        {
            return HIPTENSOR_STATUS_SUCCESS;
        }

        char msg[256];
        snprintf(msg,
                 sizeof(msg),
                 "%s (%s, %d) is not a binary operator; expected HIPTENSOR_OP_ADD, "
                 "HIPTENSOR_OP_MUL, HIPTENSOR_OP_MAX or HIPTENSOR_OP_MIN",
                 opName,
                 opTypeToString(op).c_str(),
                 static_cast<int>(op));
        Logger::instance()->logError(apiFuncName, msg);
        return HIPTENSOR_STATUS_INVALID_VALUE;
    }

    // Read and environment variable and check if it's value evaluates to true or false.
    // "ON", "on" and "1" evaluates to true, any other value or the absense of the value
    // evaluates to false.
    inline bool checkEnvironmentVariableEnabled(const char* name)
    {
        auto var = getEnvironmentVariable(name);
        if(!var.has_value())
        {
            return false;
        }

        std::string upper = var.value();
        std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
        if((upper.compare("ON") == 0) || (upper.compare("1") == 0))
        {
            return true;
        }

        return false;
    }

    // The scaling factors of an operation take the scalar type that its compute descriptor
    // maps to, so no operation descriptor can be created without one. The integer descriptors
    // are valid enumerators that have no scalar type yet, so they are not supported;
    // HIPTENSOR_COMPUTE_DESC_NONE and values that are not enumerators are invalid.
    inline hiptensorStatus_t checkComputeDescriptor(char const*                  apiFuncName,
                                                    hiptensorComputeDescriptor_t descCompute)
    {
        if(convertToHipTensorDataType(descCompute))
        {
            return HIPTENSOR_STATUS_SUCCESS;
        }

        char msg[256];
        switch(descCompute)
        {
        case HIPTENSOR_COMPUTE_DESC_8U:
        case HIPTENSOR_COMPUTE_DESC_8I:
        case HIPTENSOR_COMPUTE_DESC_32U:
        case HIPTENSOR_COMPUTE_DESC_32I:
            snprintf(msg,
                     sizeof(msg),
                     "Unsupported compute descriptor (0x%X): integer compute types are not "
                     "supported",
                     static_cast<unsigned int>(descCompute));
            Logger::instance()->logError(apiFuncName, msg);
            return HIPTENSOR_STATUS_NOT_SUPPORTED;
        default:
            snprintf(msg,
                     sizeof(msg),
                     "Invalid compute descriptor (0x%X): it has no scalar type",
                     static_cast<unsigned int>(descCompute));
            Logger::instance()->logError(apiFuncName, msg);
            return HIPTENSOR_STATUS_INVALID_VALUE;
        }
    }

    /** @name static_for
     *  @{
     */
    template <size_t N, typename Func, size_t... I>
    constexpr void static_for_impl(Func&& func, std::index_sequence<I...>)
    {
        (func(std::integral_constant<size_t, I>{}), ...);
    }

    template <size_t N, typename Func>
    constexpr void static_for(Func&& func)
    {
        static_for_impl<N>(std::forward<Func>(func), std::make_index_sequence<N>{});
    }
    /** @} */

    template <typename T, typename U, size_t N>
    void convertVectorToCkArray(std::vector<T> const& v, std::array<U, N>& a)
    {
        std::copy_n(v.begin(), N, a.begin());
    }

    template <typename T>
    hiptensorStatus_t getSortingIndices(const T*          referenceOrder,
                                        size_t            referenceSize,
                                        const T*          elementsToSort,
                                        size_t            elementsSize,
                                        std::vector<int>& sortingIndices)
    {
        // Create a position map for elements in the reference order
        std::unordered_map<T, int> elementPosition;
        for(size_t i = 0; i < referenceSize; ++i)
        {
            elementPosition[referenceOrder[i]] = static_cast<int>(i);
        }

        // Verify all elements in elementsToSort exist in referenceOrder. For the modes of a
        // reduction, an output mode that the input does not carry is NOT_SUPPORTED, as
        // hiptensorCreateReduction reports it.
        for(size_t i = 0; i < elementsSize; ++i)
        {
            if(elementPosition.find(elementsToSort[i]) == elementPosition.end())
            {
                return HIPTENSOR_STATUS_NOT_SUPPORTED;
            }
        }

        // Resize the output vector to match input size
        sortingIndices.resize(elementsSize);

        // Create indices vector [0, 1, 2, ..., elementsSize-1]
        std::iota(sortingIndices.begin(), sortingIndices.end(), 0);

        // Sort indices based on the order of corresponding elements in referenceOrder
        std::sort(sortingIndices.begin(),
                  sortingIndices.end(),
                  [elementsToSort, &elementPosition](int i, int j) {
                      return elementPosition[elementsToSort[i]]
                             < elementPosition[elementsToSort[j]];
                  });

        return HIPTENSOR_STATUS_SUCCESS;
    }

    template <typename T>
    hiptensorStatus_t applySortingIndices(const std::vector<int>& sortingIndices,
                                          std::vector<T>&         vector)
    {
        // Check if sizes match
        if(sortingIndices.size() != vector.size())
        {
            return HIPTENSOR_STATUS_INVALID_VALUE;
        }

        // Resize output vector
        std::vector<T> sortedVector = std::vector<T>(vector.size());

        // Apply sorting indices
        for(size_t i = 0; i < sortingIndices.size(); ++i)
        {
            auto index = sortingIndices[i];
            if(index < 0 || index >= static_cast<int>(vector.size()))
            {
                return HIPTENSOR_STATUS_INVALID_VALUE;
            }
            sortedVector[i] = vector[index];
        }
        vector = sortedVector;

        return HIPTENSOR_STATUS_SUCCESS;
    }

    /** @name CK type tuple to hiptensor type tuple transform functions
     *  @{
     *
     *  ck::Tuple<ck::bhalf, float> => ck::Tuple<bfloat16_t, float>
     */
    // Primary template for the type transformer
    template <typename T>
    struct CkTypeTupleToHiptensorTypeTupleTransformer
    {
        using type = T;
    };

    // Specialization to transform ck::bhalf_t to bf16
    template <>
    struct CkTypeTupleToHiptensorTypeTupleTransformer<ck::bhalf_t>
    {
        using type = bfloat16_t;
    };

    // Recursive template to transform each tuple type
    template <typename Tuple, typename = std::make_index_sequence<Tuple::Size()>>
    struct TupleCkTypeTupleToHiptensorTypeTupleTransformer;

    template <typename Tuple, size_t... Indices>
    struct TupleCkTypeTupleToHiptensorTypeTupleTransformer<Tuple, std::index_sequence<Indices...>>
    {
        using type = ck::Tuple<typename CkTypeTupleToHiptensorTypeTupleTransformer<
            ck::tuple_element_t<Indices, Tuple>>::type...>;
    };

    // Convenient type alias for easier usage
    template <typename Tuple>
    using tuple_ck_type_tuple_to_hiptensor_type_tuple_t =
        typename TupleCkTypeTupleToHiptensorTypeTupleTransformer<Tuple>::type;
    /** @} */

// define a macro since it can convert `paramName` to a string
#define CheckApiParams(checkResult, logger, errorCode, paramName) \
    if(!paramName)                                                \
    {                                                             \
        printErrorMessage(logger, errorCode, #paramName);         \
        checkResult = errorCode;                                  \
    }

// A rank-0 tensor carries no modes, so a null mode array is only an error when its
// descriptor declares at least one. `descName` must already be known to be non-null.
#define CheckApiModes(checkResult, logger, errorCode, descName, modeName) \
    if(!descName->mLengths.empty() && !modeName)                          \
    {                                                                     \
        printErrorMessage(logger, errorCode, #modeName);                  \
        checkResult = errorCode;                                          \
    }

} // namespace hiptensor
