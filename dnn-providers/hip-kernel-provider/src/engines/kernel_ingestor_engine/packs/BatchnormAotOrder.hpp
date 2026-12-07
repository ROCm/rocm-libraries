// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "engines/kernel_ingestor_engine/packs/BatchnormAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/BatchnormAotOrderModel.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

/// @file BatchnormAotOrder.hpp
/// The static default order of the batchnorm AOT engines: which serving instance runs first when
/// no ranker or autotune sweep decides. A port of rocke/library/dispatch/batchnorm_default_order.py:
/// the model (boosted trees, BatchnormAotOrderModel.hpp, generated from rocKE's model files by
/// IngestorGenerator's make_bn_default_order.py) predicts the log of an instance's time over
/// the best instance of the problem from integer features of the problem, the instance and its
/// plan. The inputs, the integer thresholds and the order of the sums are the adapter's, so the
/// two evaluations give the same double.
namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot
{

/// Weight of the pack's catalog order in the engine's score (ORDER_TIE_WEIGHT of the adapter).
inline constexpr double ORDER_TIE_WEIGHT = 1e-6;
inline constexpr double ORDER_PREDICTION_FLOOR = -1.0;
inline constexpr double ORDER_PREDICTION_CEIL = 100.0;

using OrderFeatures = std::array<int64_t, order_model::FEATURE_COUNT>;

inline int64_t bitLength(int64_t value)
{
    int64_t length = 0;
    while(value > 0)
    {
        ++length;
        value >>= 1;
    }
    return length;
}

/// The model input of @p instance on @p problem with @p plan (the plan of that instance at its
/// geometry rank): FEATURES of the adapter, in order.
inline OrderFeatures
    orderFeatures(const Instance& instance, const Problem& problem, const Plan& plan)
{
    const int64_t hw = problem.h * problem.w;
    const int64_t m = problem.n * hw;
    const int64_t bytes = m * problem.c * elementBytes(problem.dtype);
    const auto& first = plan.steps.front();
    const auto& main = plan.steps.back();
    const int64_t gridMain = main.grid[0] * main.grid[1] * main.grid[2];
    const int64_t gridFirst = first.grid[0] * first.grid[1] * first.grid[2];
    const int64_t ctas = std::max<int64_t>(1, gridMain);
    const int64_t threads = ctas * std::max<int64_t>(1, main.block);
    const auto spans = plan.memsetSpans();
    // How the problem's extents fit the kernel's tiles.
    const int64_t vecLen = std::max<int64_t>(1, instance.vec);
    const int64_t bv = std::max<int64_t>(1, instance.blockSize * vecLen);
    const int64_t tile = std::max<int64_t>(1, instance.tx * instance.vec);
    const int64_t tiles = instance.tx != 0 ? ceilDiv(problem.c, tile) : 0;
    OrderFeatures f{};
    size_t i = 0;
    for(const int64_t v : {problem.n,
                           problem.c,
                           hw,
                           m,
                           bitLength(problem.n),
                           bitLength(problem.c),
                           bitLength(hw),
                           bitLength(m),
                           bitLength(bytes),
                           int64_t{problem.layout == Layout::NHWC},
                           int64_t{problem.outDtype != OutDtype::SAME},
                           int64_t{problem.op != Op::INFER && problem.saved},
                           static_cast<int64_t>(problem.dtype),
                           static_cast<int64_t>(instance.family),
                           static_cast<int64_t>(instance.role),
                           instance.blockSize,
                           instance.vec,
                           instance.channelsPerBlock,
                           instance.nGroups,
                           instance.fastReduce,
                           instance.unroll,
                           instance.aligned,
                           instance.tx,
                           instance.regs,
                           instance.waves,
                           instance.cpw,
                           instance.npw,
                           instance.slots,
                           instance.regChunks,
                           instance.recomputeStats,
                           static_cast<int64_t>(plan.steps.size()),
                           gridMain,
                           gridFirst,
                           main.block,
                           spans ? static_cast<int64_t>(spans->size()) : int64_t{0},
                           plan.workspaceBytes(),
                           plan.statsLaunches,
                           instance.geomRank,
                           bytes / ctas,
                           bytes / threads,
                           gridMain / std::max<int64_t>(1, problem.c),
                           tiles,
                           tiles != 0 ? (problem.c * 100) / (tiles * tile) : int64_t{0},
                           hw % vecLen,
                           (instance.family == Family::DYN || instance.family == Family::BWD)
                               ? (hw * 100) / (ceilDiv(hw, bv) * bv)
                               : int64_t{0},
                           instance.blockSize != 0 ? m % bv : int64_t{0},
                           instance.ragged})
    {
        f[i++] = v;
    }
    return f;
}

namespace detail
{

template <typename Features,
          typename Feature,
          typename Threshold,
          typename Left,
          typename Right,
          typename Value,
          typename Roots>
double evaluate(double base,
                const Features& x,
                const Feature& feature,
                const Threshold& threshold,
                const Left& left,
                const Right& right,
                const Value& value,
                const Roots& roots)
{
    double total = base;
    for(const int32_t root : roots)
    {
        int32_t node = root;
        while(feature[static_cast<size_t>(node)] >= 0)
        {
            const auto at = static_cast<size_t>(node);
            node = x[static_cast<size_t>(feature[at])] <= threshold[at] ? left[at] : right[at];
        }
        total += value[static_cast<size_t>(node)];
    }
    return total;
}

} // namespace detail

/// The model's predicted log time ratio of an instance of engine @p op.
inline double orderPrediction(Op op, const OrderFeatures& x)
{
    namespace m = order_model;
    switch(op)
    {
    case Op::INFER:
        return detail::evaluate(m::INFER_BASE,
                                x,
                                m::INFER_FEATURE,
                                m::INFER_THRESHOLD,
                                m::INFER_LEFT,
                                m::INFER_RIGHT,
                                m::INFER_VALUE,
                                m::INFER_ROOTS);
    case Op::FWD_TRAIN:
        return detail::evaluate(m::FWD_TRAIN_BASE,
                                x,
                                m::FWD_TRAIN_FEATURE,
                                m::FWD_TRAIN_THRESHOLD,
                                m::FWD_TRAIN_LEFT,
                                m::FWD_TRAIN_RIGHT,
                                m::FWD_TRAIN_VALUE,
                                m::FWD_TRAIN_ROOTS);
    case Op::BWD:
    default:
        return detail::evaluate(m::BWD_BASE,
                                x,
                                m::BWD_FEATURE,
                                m::BWD_THRESHOLD,
                                m::BWD_LEFT,
                                m::BWD_RIGHT,
                                m::BWD_VALUE,
                                m::BWD_ROOTS);
    }
}

/// A score in (0, 1], higher for a lower prediction: the model's part of the engine's score.
inline double orderScore(Op op, const OrderFeatures& x)
{
    const double prediction
        = std::min(std::max(orderPrediction(op, x), ORDER_PREDICTION_FLOOR), ORDER_PREDICTION_CEIL);
    return 1.0 / (2.0 + prediction);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot
