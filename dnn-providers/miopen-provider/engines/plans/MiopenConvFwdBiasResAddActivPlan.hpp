// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "MiopenActivationDescriptor.hpp"
#include "MiopenConvDescriptor.hpp"
#include "MiopenTensor.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivChecks.hpp"

namespace miopen_plugin
{

// Execution plan for 4-node ConvFwd + Add(z) + Add(bias) + ReLU or 5-node
// ConvFwd + Mul(z, alpha2) + Add + Add(bias) + ReLU (either ADD order),
// backed by miopenConvolutionBiasActivationForward.
class MiopenConvFwdBiasResAddActivPlan : public hipdnn_plugin_sdk::IPlan<HipdnnMiopenHandle>
{
public:
    explicit MiopenConvFwdBiasResAddActivPlan(
        const conv_fwd_bias_res_add_activ_applicability::ConvFwdBiasResAddActivConfig& config,
        const HipdnnMiopenSettings& executionSettings = {});

    MiopenConvFwdBiasResAddActivPlan(const MiopenConvFwdBiasResAddActivPlan&) = delete;
    MiopenConvFwdBiasResAddActivPlan& operator=(const MiopenConvFwdBiasResAddActivPlan&) = delete;

    MiopenConvFwdBiasResAddActivPlan(MiopenConvFwdBiasResAddActivPlan&&) = delete;
    MiopenConvFwdBiasResAddActivPlan& operator=(MiopenConvFwdBiasResAddActivPlan&&) = delete;

    ~MiopenConvFwdBiasResAddActivPlan() override = default;

    const MiopenTensor& x() const;
    const MiopenTensor& w() const;
    const MiopenTensor& z() const;
    const MiopenTensor& bias() const;
    const MiopenTensor& y() const;
    const MiopenConvDescriptor& conv() const;
    const MiopenActivationDescriptor& activ() const;
    float alpha2() const;

    size_t getWorkspaceSize(const HipdnnMiopenHandle& handle) const override;

    void execute(const HipdnnMiopenHandle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace = nullptr) const override;

private:
    MiopenTensor _x;
    MiopenTensor _w;
    MiopenTensor _z;
    MiopenTensor _bias;
    MiopenTensor _y;
    MiopenConvDescriptor _conv;
    MiopenActivationDescriptor _activ;
    float _alpha2{1.0f};
    HipdnnMiopenSettings _executionSettings;
};

} // namespace miopen_plugin
