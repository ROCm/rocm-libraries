// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "MiopenActivationDescriptor.hpp"
#include "MiopenUtils.hpp"

#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace miopen_plugin
{

namespace
{
miopen_utils::ActivationParams
    mapActivation(const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes& attributes)
{
    miopen_utils::ActivationParams params;
    HIPDNN_PREPEND_MESSAGE_ON_THROW(params
                                    = miopen_utils::mapPointwiseModeToMiopenActivation(attributes),
                                    "MiopenActivationDescriptor: ");
    return params;
}

void createDescriptor(miopenActivationDescriptor_t& descriptor,
                      miopenActivationMode_t mode,
                      double alpha,
                      double beta,
                      double gamma)
{
    THROW_ON_MIOPEN_FAILURE(miopenCreateActivationDescriptor(&descriptor));
    THROW_ON_MIOPEN_FAILURE(miopenSetActivationDescriptor(descriptor, mode, alpha, beta, gamma));
}
} // namespace

MiopenActivationDescriptor::MiopenActivationDescriptor(
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes& pointwiseAttrs)
{
    const auto params = mapActivation(pointwiseAttrs);
    createDescriptor(_descriptor, params.mode, params.alpha, params.beta, params.gamma);
}

MiopenActivationDescriptor::MiopenActivationDescriptor(miopenActivationMode_t mode,
                                                       double alpha,
                                                       double beta,
                                                       double gamma)
{
    createDescriptor(_descriptor, mode, alpha, beta, gamma);
}

MiopenActivationDescriptor::MiopenActivationDescriptor(MiopenActivationDescriptor&& other) noexcept
    : _descriptor(other._descriptor)
{
    other._descriptor = nullptr;
}

MiopenActivationDescriptor&
    MiopenActivationDescriptor::operator=(MiopenActivationDescriptor&& other) noexcept
{
    if(this == &other)
    {
        return *this;
    }

    if(_descriptor != nullptr)
    {
        LOG_ON_MIOPEN_FAILURE(miopenDestroyActivationDescriptor(_descriptor));
    }

    _descriptor = other._descriptor;
    other._descriptor = nullptr;
    return *this;
}

MiopenActivationDescriptor::~MiopenActivationDescriptor()
{
    if(_descriptor != nullptr)
    {
        LOG_ON_MIOPEN_FAILURE(miopenDestroyActivationDescriptor(_descriptor));
    }
}

miopenActivationDescriptor_t MiopenActivationDescriptor::activationDescriptor() const
{
    return _descriptor;
}

} // namespace miopen_plugin
