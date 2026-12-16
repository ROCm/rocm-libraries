// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file PointwiseAttributes.hpp
 * @brief Attributes for element-wise (pointwise) operations
 *
 * This file defines the PointwiseAttributes class for configuring pointwise
 * operations including activation functions, arithmetic, and other element-wise ops.
 */

#pragma once

#include "Attributes.hpp"
#include "TensorAttributes.hpp"
#include <hipdnn_frontend/Types.hpp>
#include <memory>
#include <optional>
#include <unordered_map>

namespace hipdnn_frontend::graph
{

/**
 * @class PointwiseAttributes
 * @brief Configuration for element-wise (pointwise) operations
 *
 * PointwiseAttributes specifies the parameters for pointwise operations that
 * operate element-wise on tensors. This includes:
 * - Activation functions: RELU_FWD, SIGMOID_FWD, TANH_FWD, GELU_FWD, ELU_FWD, SWISH_FWD, etc.
 * - Arithmetic operations: ADD, MUL, SUB, DIV, etc.
 * - Comparison operations: CMP_EQ, CMP_GT, etc.
 * - Other supported pointwise operations as defined in PointwiseMode
 *
 * @code{.cpp}
 * // ReLU activation
 * auto y = graph.pointwise(x, PointwiseAttributes()
 *              .set_mode(PointwiseMode::RELU_FWD));
 *
 * // Leaky ReLU with negative slope
 * auto y = graph.pointwise(x, PointwiseAttributes()
 *              .set_mode(PointwiseMode::RELU_FWD)
 *              .set_relu_lower_clip_slope(0.01f));
 *
 * // Element-wise addition
 * auto c = graph.pointwise(a, b, PointwiseAttributes()
 *              .set_mode(PointwiseMode::ADD));
 * @endcode
 *
 * **ReLU parameters (RELU_FWD / RELU_BWD):**
 * y = x for lower_clip <= x <= upper_clip, y = upper_clip above, and below
 * lower_clip y = lower_clip + slope * (x - lower_clip). An unset lower clip
 * means 0, an unset upper clip means no upper bound, and an unset slope or a
 * slope of exactly 0 means no leaky slope, so equivalent encodings select the
 * same operation.
 *
 * **Mode parameters:**
 * Only the parameters of the node's mode reach the backend, as in cudnn-frontend:
 * the ReLU clips and slope for RELU_FWD / RELU_BWD, swish_beta for SWISH_FWD /
 * SWISH_BWD, elu_alpha for ELU_FWD / ELU_BWD, softplus_beta for SOFTPLUS_FWD /
 * SOFTPLUS_BWD and axis for GEN_INDEX. A parameter set on any other mode is
 * dropped when the graph is lowered.
 *
 * **GEN_INDEX:**
 * Fills the output with each element's index along axis. The axis is required and
 * must lie in [0, rank - 1] of the output tensor. An unset axis is sent as -1, as
 * in cudnn-frontend, and the backend rejects it, like any axis outside that range,
 * when the operation graph is built; validate() does not check it. A tensor passed
 * as input only supplies the output's shape and is never read.
 *
 * **Tensor Shapes:**
 * Pointwise operations are dimension-agnostic — input tensors can have any shape.
 * For binary and ternary operations, inputs are broadcast using NumPy-style rules
 * (dimensions compared right-to-left; compatible if equal or 1).
 *
 * @see Graph::pointwise(), PointwiseMode
 */
class PointwiseAttributes : public Attributes<PointwiseAttributes>
{
public:
    PointwiseAttributes() = default;

    /// @brief Get the pointwise operation mode
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseMode get_mode() const
    {
        return mode;
    }
    /// @brief Get ReLU lower clipping bound (unset means 0)
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::optional<float> get_relu_lower_clip() const
    {
        return relu_lower_clip;
    }
    /// @brief Get ReLU upper clipping bound (unset means no upper bound)
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::optional<float> get_relu_upper_clip() const
    {
        return relu_upper_clip;
    }
    /// @brief Get slope for Leaky ReLU (negative region); unset or 0 means no slope
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::optional<float> get_relu_lower_clip_slope() const
    {
        return relu_lower_clip_slope;
    }
    /// @brief Get Swish activation beta parameter
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::optional<float> get_swish_beta() const
    {
        return swish_beta;
    }
    /// @brief Get ELU activation alpha parameter
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::optional<float> get_elu_alpha() const
    {
        return elu_alpha;
    }
    /// @brief Get Softplus activation beta parameter
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::optional<float> get_softplus_beta() const
    {
        return softplus_beta;
    }
    /// @brief Get the axis for axis-dependent modes (GEN_INDEX)
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::optional<int64_t> get_axis() const
    {
        return axis;
    }
    /// @brief Get the first input tensor
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> get_input_0() const
    {
        return getInput(InputNames::IN_0);
    }
    /// @brief Get the second input tensor (for binary ops)
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> get_input_1() const
    {
        return getInput(InputNames::IN_1);
    }
    /// @brief Get the third input tensor (for ternary ops)
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> get_input_2() const
    {
        return getInput(InputNames::IN_2);
    }
    /// @brief Get the output tensor
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> get_output_0() const
    {
        return getOutput(OutputNames::OUT_0);
    }

    /**
     * @brief Set the pointwise operation mode
     * @param value The operation to perform (see PointwiseMode enum)
     * @return Reference to this for method chaining
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_mode(PointwiseMode value)
    {
        mode = value;
        return *this;
    }
    /// @brief Set ReLU lower clipping bound; leaving it unset is the same as 0
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_relu_lower_clip(float value)
    {
        relu_lower_clip = value;
        return *this;
    }
    /// @brief Set ReLU upper clipping bound; leaving it unset means no upper bound
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_relu_upper_clip(float value)
    {
        relu_upper_clip = value;
        return *this;
    }
    /// @brief Set Leaky ReLU slope below the lower clip; leaving it unset is the same as 0
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_relu_lower_clip_slope(float value)
    {
        relu_lower_clip_slope = value;
        return *this;
    }
    /// @brief Set the Swish beta (SWISH_FWD / SWISH_BWD only); leaving it unset is the same as 1
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_swish_beta(float value)
    {
        swish_beta = value;
        return *this;
    }
    /// @brief Set the ELU alpha (ELU_FWD / ELU_BWD only); leaving it unset is the same as 1
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_elu_alpha(float value)
    {
        elu_alpha = value;
        return *this;
    }
    /// @brief Set the Softplus beta (SOFTPLUS_FWD / SOFTPLUS_BWD only); unset is the same as 1
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_softplus_beta(float value)
    {
        softplus_beta = value;
        return *this;
    }
    /// @brief Set the GEN_INDEX axis, in [0, rank - 1] of the output tensor; required for GEN_INDEX
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_axis(int64_t value)
    {
        axis = value;
        return *this;
    }
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_input_0(const std::shared_ptr<TensorAttributes>& input0)
    {
        return setInput(InputNames::IN_0, input0);
    }
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_input_0(std::shared_ptr<TensorAttributes>&& input0)
    {
        return setInput(InputNames::IN_0, std::move(input0));
    }
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_input_1(const std::shared_ptr<TensorAttributes>& input1)
    {
        return setInput(InputNames::IN_1, input1);
    }
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_input_1(std::shared_ptr<TensorAttributes>&& input1)
    {
        return setInput(InputNames::IN_1, std::move(input1));
    }
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_input_2(const std::shared_ptr<TensorAttributes>& input2)
    {
        return setInput(InputNames::IN_2, input2);
    }
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_input_2(std::shared_ptr<TensorAttributes>&& input2)
    {
        return setInput(InputNames::IN_2, std::move(input2));
    }
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_output_0(const std::shared_ptr<TensorAttributes>& output0)
    {
        return setOutput(OutputNames::OUT_0, output0);
    }
    // NOLINTNEXTLINE(readability-identifier-naming)
    PointwiseAttributes& set_output_0(std::shared_ptr<TensorAttributes>&& output0)
    {
        return setOutput(OutputNames::OUT_0, std::move(output0));
    }

    /// Input tensor identifiers
    enum class InputNames
    {
        IN_0 = 0, ///< First input tensor (for unary ops)
        IN_1 = 1, ///< Second input tensor (for binary ops)
        IN_2 = 2, ///< Third input tensor (for ternary ops)
    };
    typedef InputNames input_names; ///< @brief Type alias for InputNames

    /// Output tensor identifiers
    enum class OutputNames
    {
        OUT_0 = 0, ///< Output tensor
    };
    typedef OutputNames output_names; ///< @brief Type alias for OutputNames

    std::unordered_map<InputNames, std::shared_ptr<TensorAttributes>> inputs; ///< Input tensors
    std::unordered_map<OutputNames, std::shared_ptr<TensorAttributes>> outputs; ///< Output tensors

    // NOLINTBEGIN(readability-identifier-naming)
    PointwiseMode mode = PointwiseMode::NOT_SET; ///< The operation mode
    std::optional<float> relu_lower_clip = std::nullopt; ///< ReLU lower clip bound
    std::optional<float> relu_upper_clip = std::nullopt; ///< ReLU upper clip bound
    std::optional<float> relu_lower_clip_slope = std::nullopt; ///< Leaky ReLU slope
    std::optional<int64_t> axis = std::nullopt; ///< Axis for GEN_INDEX
    std::optional<float> swish_beta = std::nullopt; ///< Swish beta parameter
    std::optional<float> elu_alpha = std::nullopt; ///< ELU alpha parameter
    std::optional<float> softplus_beta = std::nullopt; ///< Softplus beta parameter
    // NOLINTEND(readability-identifier-naming)

    /**
     * @brief Custom equality hook for pointwise-specific attributes
     *
     * Compares the operation mode and its associated numeric parameters
     * (clip bounds, slope, axis, and activation-specific constants) — all
     * of which define the mathematical semantics of the pointwise op rather
     * than tensor layout, so logical and strict equality coincide here.
     */
    bool logicallyEqualsImpl(const PointwiseAttributes& other) const
    {
        return mode == other.mode && relu_lower_clip == other.relu_lower_clip
               && relu_upper_clip == other.relu_upper_clip
               && relu_lower_clip_slope == other.relu_lower_clip_slope && axis == other.axis
               && swish_beta == other.swish_beta && elu_alpha == other.elu_alpha
               && softplus_beta == other.softplus_beta;
    }

    /// @brief Strict equality delegates to logical equality; no layout-only
    ///        fields exist in this class to distinguish the two checks.
    bool strictEqualsImpl(const PointwiseAttributes& other) const
    {
        return logicallyEqualsImpl(other);
    }
};
typedef PointwiseAttributes Pointwise_attributes; ///< @brief Compatibility alias
} // namespace hipdnn_frontend::graph
