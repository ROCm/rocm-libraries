// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Public wrapper for the MIOpen public/private library split: the extern "C"
// stubs for the entry points that do more than pass a call through, and for the
// wrapper's own functions in <miopen/hipdnn_forwarding.h>. Every other entry
// point in <miopen/miopen.h> or <miopen/miopen_internal.h> has a generated
// pass-through stub in wrapper_passthrough.cpp. This file is compiled into
// libMIOpen.so.
//
// Apart from miopenGetErrorString and the wrapper's own functions (which have
// no _impl), each stub opens with a dispatch macro (routing.hpp), which forwards
// the call to hipDNN when MIOPEN_HIPDNN_FORWARDING and the compile-time
// forwarding set say so; otherwise the stub calls the matching _impl symbol in
// the private library (libMIOpen_private.so), declared in miopen_impl.h. The
// private library's definitions are renamed to _impl by force-including
// miopen_private_rename.h, so these stubs are the only definitions of the public
// miopenFoo names. This file is compiled without that rename header, so it sees
// the public names declared in <miopen/miopen.h> and
// <miopen/miopen_internal.h>.
//
// To give an entry point custom behaviour, move its stub from
// wrapper_passthrough.cpp into this file, edit it, and rerun
// script/generate_wrapper_sources.py, which skips every entry point defined
// here. Forgetting to rerun it leaves two definitions of the stub and a
// "duplicate symbol" (lld) or "multiple definition" (GNU ld) link error. A new
// entry point in miopen.h or miopen_internal.h needs no edit here. A new
// wrapper-only function does: it is declared in hipdnn_forwarding.h, listed in
// test/public_abi/wrapper_only_symbols.txt, and its stub is written here.
//
// Pass the stub's own function token to MIOPEN_WRAPPER_DISPATCH, never a string
// or a neighbouring stub's name. The wrong name trips an assertion in a debug
// build; in a release build it silently never forwards.

// If the rename header ever reached this file (say, because -include or
// MIOPEN_BUILDING_PRIVATE were widened from PRIVATE to PUBLIC on the private
// target), every stub below would silently become
// `miopenFoo_impl(...) { return miopenFoo_impl(...); }`. That links cleanly,
// drops the public symbol, and recurses forever at runtime, so fail at compile
// time instead.
#ifdef MIOPEN_BUILDING_PRIVATE
#error "wrapper.cpp must not be compiled as part of the private library"
#endif

#include <miopen/miopen.h>
// Without this header's MIOPEN_EXPORT declaration, hidden visibility would leave
// miopenGetLastForwardedError unexported.
#include <miopen/hipdnn_forwarding.h>

#include "hipdnn_batchnorm.hpp"
#include "hipdnn_conv.hpp"
#include "hipdnn_graph.hpp"
#include "hipdnn_pooling.hpp"
#include "miopen_impl.h"
#include "routing.hpp"

#ifdef miopenCreate
#error "miopen_private_rename.h leaked into the public wrapper"
#endif

extern "C" const char* miopenGetErrorString(miopenStatus_t error)
{
    const char* const native = miopenGetErrorString_impl(error);
    // A forwarded failure and the same status raised by MIOpen itself are
    // otherwise indistinguishable, which makes a hipDNN problem look like an
    // MIOpen one.
    if(const char* const forwarded = ::miopen::wrapper::hipdnn::PrefixedErrorString(error, native))
        return forwarded;
    return native;
}

// No dispatch macro: its MIOpen route would clear the state read here.
extern "C" miopenStatus_t miopenGetLastForwardedError(miopenStatus_t* forwardedStatus)
{
    if(forwardedStatus == nullptr)
        return miopenStatusBadParm;
    if(!::miopen::wrapper::hipdnn::LastForwardedFailure(forwardedStatus))
        *forwardedStatus = miopenStatusSuccess;
    return miopenStatusSuccess;
}

extern "C" miopenStatus_t miopenCreate(miopenHandle_t* handle)
{
    MIOPEN_WRAPPER_DISPATCH(miopenCreate);
    const miopenStatus_t status = miopenCreate_impl(handle);
    if(status == miopenStatusSuccess)
        ::miopen::wrapper::hipdnn::RecordHandleDevice(*handle);
    return status;
}

extern "C" miopenStatus_t miopenCreateWithStream(miopenHandle_t* handle,
                                                 miopenAcceleratorQueue_t stream)
{
    MIOPEN_WRAPPER_DISPATCH(miopenCreateWithStream);
    const miopenStatus_t status = miopenCreateWithStream_impl(handle, stream);
    if(status == miopenStatusSuccess)
        ::miopen::wrapper::hipdnn::RecordHandleDevice(*handle);
    return status;
}

extern "C" miopenStatus_t miopenDestroy(miopenHandle_t handle)
{
    // Unconditional, and before the dispatch hook: this handle may have been
    // forwarded earlier in the process, even if miopenDestroy itself is never on
    // the hipDNN route.
    ::miopen::wrapper::hipdnn::ReleaseHandle(handle);
    MIOPEN_WRAPPER_DISPATCH(miopenDestroy);
    return miopenDestroy_impl(handle);
}

extern "C" miopenStatus_t miopenConvolutionForward(miopenHandle_t handle,
                                                   const void* alpha,
                                                   const miopenTensorDescriptor_t xDesc,
                                                   const void* x,
                                                   const miopenTensorDescriptor_t wDesc,
                                                   const void* w,
                                                   const miopenConvolutionDescriptor_t convDesc,
                                                   miopenConvFwdAlgorithm_t algo,
                                                   const void* beta,
                                                   const miopenTensorDescriptor_t yDesc,
                                                   void* y,
                                                   void* workSpace,
                                                   size_t workSpaceSize)
{
    MIOPEN_WRAPPER_FORWARD(miopenConvolutionForward,
                           ::miopen::wrapper::hipdnn::ConvolutionForward(handle,
                                                                         alpha,
                                                                         xDesc,
                                                                         x,
                                                                         wDesc,
                                                                         w,
                                                                         convDesc,
                                                                         algo,
                                                                         beta,
                                                                         yDesc,
                                                                         y,
                                                                         workSpace,
                                                                         workSpaceSize));
    return miopenConvolutionForward_impl(handle,
                                         alpha,
                                         xDesc,
                                         x,
                                         wDesc,
                                         w,
                                         convDesc,
                                         algo,
                                         beta,
                                         yDesc,
                                         y,
                                         workSpace,
                                         workSpaceSize);
}

extern "C" miopenStatus_t
miopenConvolutionBackwardData(miopenHandle_t handle,
                              const void* alpha,
                              const miopenTensorDescriptor_t dyDesc,
                              const void* dy,
                              const miopenTensorDescriptor_t wDesc,
                              const void* w,
                              const miopenConvolutionDescriptor_t convDesc,
                              miopenConvBwdDataAlgorithm_t algo,
                              const void* beta,
                              const miopenTensorDescriptor_t dxDesc,
                              void* dx,
                              void* workSpace,
                              size_t workSpaceSize)
{
    MIOPEN_WRAPPER_FORWARD(miopenConvolutionBackwardData,
                           ::miopen::wrapper::hipdnn::ConvolutionBackwardData(handle,
                                                                              alpha,
                                                                              dyDesc,
                                                                              dy,
                                                                              wDesc,
                                                                              w,
                                                                              convDesc,
                                                                              algo,
                                                                              beta,
                                                                              dxDesc,
                                                                              dx,
                                                                              workSpace,
                                                                              workSpaceSize));
    return miopenConvolutionBackwardData_impl(handle,
                                              alpha,
                                              dyDesc,
                                              dy,
                                              wDesc,
                                              w,
                                              convDesc,
                                              algo,
                                              beta,
                                              dxDesc,
                                              dx,
                                              workSpace,
                                              workSpaceSize);
}

extern "C" miopenStatus_t
miopenConvolutionBackwardWeights(miopenHandle_t handle,
                                 const void* alpha,
                                 const miopenTensorDescriptor_t dyDesc,
                                 const void* dy,
                                 const miopenTensorDescriptor_t xDesc,
                                 const void* x,
                                 const miopenConvolutionDescriptor_t convDesc,
                                 miopenConvBwdWeightsAlgorithm_t algo,
                                 const void* beta,
                                 const miopenTensorDescriptor_t dwDesc,
                                 void* dw,
                                 void* workSpace,
                                 size_t workSpaceSize)
{
    MIOPEN_WRAPPER_FORWARD(miopenConvolutionBackwardWeights,
                           ::miopen::wrapper::hipdnn::ConvolutionBackwardWeights(handle,
                                                                                 alpha,
                                                                                 dyDesc,
                                                                                 dy,
                                                                                 xDesc,
                                                                                 x,
                                                                                 convDesc,
                                                                                 algo,
                                                                                 beta,
                                                                                 dwDesc,
                                                                                 dw,
                                                                                 workSpace,
                                                                                 workSpaceSize));
    return miopenConvolutionBackwardWeights_impl(handle,
                                                 alpha,
                                                 dyDesc,
                                                 dy,
                                                 xDesc,
                                                 x,
                                                 convDesc,
                                                 algo,
                                                 beta,
                                                 dwDesc,
                                                 dw,
                                                 workSpace,
                                                 workSpaceSize);
}

extern "C" miopenStatus_t
miopenBatchNormalizationForwardTraining(miopenHandle_t handle,
                                        miopenBatchNormMode_t bn_mode,
                                        void* alpha,
                                        void* beta,
                                        const miopenTensorDescriptor_t xDesc,
                                        const void* x,
                                        const miopenTensorDescriptor_t yDesc,
                                        void* y,
                                        const miopenTensorDescriptor_t bnScaleBiasMeanVarDesc,
                                        void* bnScale,
                                        void* bnBias,
                                        double expAvgFactor,
                                        void* resultRunningMean,
                                        void* resultRunningVariance,
                                        double epsilon,
                                        void* resultSaveMean,
                                        void* resultSaveInvVariance)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormalizationForwardTraining,
        ::miopen::wrapper::hipdnn::BatchNormalizationForwardTraining(handle,
                                                                     bn_mode,
                                                                     alpha,
                                                                     beta,
                                                                     xDesc,
                                                                     x,
                                                                     yDesc,
                                                                     y,
                                                                     bnScaleBiasMeanVarDesc,
                                                                     bnScale,
                                                                     bnBias,
                                                                     expAvgFactor,
                                                                     resultRunningMean,
                                                                     resultRunningVariance,
                                                                     epsilon,
                                                                     resultSaveMean,
                                                                     resultSaveInvVariance));
    return miopenBatchNormalizationForwardTraining_impl(handle,
                                                        bn_mode,
                                                        alpha,
                                                        beta,
                                                        xDesc,
                                                        x,
                                                        yDesc,
                                                        y,
                                                        bnScaleBiasMeanVarDesc,
                                                        bnScale,
                                                        bnBias,
                                                        expAvgFactor,
                                                        resultRunningMean,
                                                        resultRunningVariance,
                                                        epsilon,
                                                        resultSaveMean,
                                                        resultSaveInvVariance);
}

extern "C" miopenStatus_t
miopenBatchNormalizationForwardTraining_V2(miopenHandle_t handle,
                                           miopenBatchNormMode_t bn_mode,
                                           void* alpha,
                                           void* beta,
                                           const miopenTensorDescriptor_t xDesc,
                                           const void* x,
                                           const miopenTensorDescriptor_t yDesc,
                                           void* y,
                                           const miopenTensorDescriptor_t scaleDesc,
                                           const miopenTensorDescriptor_t biasVarDesc,
                                           const miopenTensorDescriptor_t savedMeanDesc,
                                           const miopenTensorDescriptor_t savedVarDesc,
                                           void* bnScale,
                                           void* bnBias,
                                           double expAvgFactor,
                                           void* resultRunningMean,
                                           void* resultRunningVariance,
                                           double epsilon,
                                           void* resultSaveMean,
                                           void* resultSaveInvVariance)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormalizationForwardTraining_V2,
        ::miopen::wrapper::hipdnn::BatchNormalizationForwardTraining_V2(handle,
                                                                        bn_mode,
                                                                        alpha,
                                                                        beta,
                                                                        xDesc,
                                                                        x,
                                                                        yDesc,
                                                                        y,
                                                                        scaleDesc,
                                                                        biasVarDesc,
                                                                        savedMeanDesc,
                                                                        savedVarDesc,
                                                                        bnScale,
                                                                        bnBias,
                                                                        expAvgFactor,
                                                                        resultRunningMean,
                                                                        resultRunningVariance,
                                                                        epsilon,
                                                                        resultSaveMean,
                                                                        resultSaveInvVariance));
    return miopenBatchNormalizationForwardTraining_V2_impl(handle,
                                                           bn_mode,
                                                           alpha,
                                                           beta,
                                                           xDesc,
                                                           x,
                                                           yDesc,
                                                           y,
                                                           scaleDesc,
                                                           biasVarDesc,
                                                           savedMeanDesc,
                                                           savedVarDesc,
                                                           bnScale,
                                                           bnBias,
                                                           expAvgFactor,
                                                           resultRunningMean,
                                                           resultRunningVariance,
                                                           epsilon,
                                                           resultSaveMean,
                                                           resultSaveInvVariance);
}

extern "C" miopenStatus_t
miopenBatchNormalizationForwardTraining_V3(miopenHandle_t handle,
                                           miopenBatchNormMode_t bn_mode,
                                           void* alpha,
                                           void* beta,
                                           const miopenTensorDescriptor_t xDesc,
                                           const void* x,
                                           const miopenTensorDescriptor_t yDesc,
                                           void* y,
                                           const miopenTensorDescriptor_t scaleDesc,
                                           const miopenTensorDescriptor_t biasVarDesc,
                                           const miopenTensorDescriptor_t savedMeanDesc,
                                           const miopenTensorDescriptor_t savedVarDesc,
                                           void* bnScale,
                                           void* bnBias,
                                           double expAvgFactor,
                                           const void* prevResultRunningMean,
                                           const void* prevResultRunningVariance,
                                           void* nextResultRunningMean,
                                           void* nextResultRunningVariance,
                                           double epsilon,
                                           void* resultSaveMean,
                                           void* resultSaveInvVariance)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormalizationForwardTraining_V3,
        ::miopen::wrapper::hipdnn::BatchNormalizationForwardTraining_V3(handle,
                                                                        bn_mode,
                                                                        alpha,
                                                                        beta,
                                                                        xDesc,
                                                                        x,
                                                                        yDesc,
                                                                        y,
                                                                        scaleDesc,
                                                                        biasVarDesc,
                                                                        savedMeanDesc,
                                                                        savedVarDesc,
                                                                        bnScale,
                                                                        bnBias,
                                                                        expAvgFactor,
                                                                        prevResultRunningMean,
                                                                        prevResultRunningVariance,
                                                                        nextResultRunningMean,
                                                                        nextResultRunningVariance,
                                                                        epsilon,
                                                                        resultSaveMean,
                                                                        resultSaveInvVariance));
    return miopenBatchNormalizationForwardTraining_V3_impl(handle,
                                                           bn_mode,
                                                           alpha,
                                                           beta,
                                                           xDesc,
                                                           x,
                                                           yDesc,
                                                           y,
                                                           scaleDesc,
                                                           biasVarDesc,
                                                           savedMeanDesc,
                                                           savedVarDesc,
                                                           bnScale,
                                                           bnBias,
                                                           expAvgFactor,
                                                           prevResultRunningMean,
                                                           prevResultRunningVariance,
                                                           nextResultRunningMean,
                                                           nextResultRunningVariance,
                                                           epsilon,
                                                           resultSaveMean,
                                                           resultSaveInvVariance);
}

extern "C" miopenStatus_t
miopenBatchNormForwardTrainingActivation(miopenHandle_t handle,
                                         miopenBatchNormMode_t bn_mode,
                                         void* alpha,
                                         void* beta,
                                         const miopenTensorDescriptor_t xDesc,
                                         const void* x,
                                         const miopenTensorDescriptor_t yDesc,
                                         void* y,
                                         const miopenTensorDescriptor_t scaleDesc,
                                         const miopenTensorDescriptor_t biasVarDesc,
                                         const miopenTensorDescriptor_t savedMeanDesc,
                                         const miopenTensorDescriptor_t savedVarDesc,
                                         void* bnScale,
                                         void* bnBias,
                                         double expAvgFactor,
                                         void* resultRunningMean,
                                         void* resultRunningVariance,
                                         double epsilon,
                                         void* resultSaveMean,
                                         void* resultSaveInvVariance,
                                         const miopenActivationDescriptor_t activDesc)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormForwardTrainingActivation,
        ::miopen::wrapper::hipdnn::BatchNormForwardTrainingActivation(handle,
                                                                      bn_mode,
                                                                      alpha,
                                                                      beta,
                                                                      xDesc,
                                                                      x,
                                                                      yDesc,
                                                                      y,
                                                                      scaleDesc,
                                                                      biasVarDesc,
                                                                      savedMeanDesc,
                                                                      savedVarDesc,
                                                                      bnScale,
                                                                      bnBias,
                                                                      expAvgFactor,
                                                                      resultRunningMean,
                                                                      resultRunningVariance,
                                                                      epsilon,
                                                                      resultSaveMean,
                                                                      resultSaveInvVariance,
                                                                      activDesc));
    return miopenBatchNormForwardTrainingActivation_impl(handle,
                                                         bn_mode,
                                                         alpha,
                                                         beta,
                                                         xDesc,
                                                         x,
                                                         yDesc,
                                                         y,
                                                         scaleDesc,
                                                         biasVarDesc,
                                                         savedMeanDesc,
                                                         savedVarDesc,
                                                         bnScale,
                                                         bnBias,
                                                         expAvgFactor,
                                                         resultRunningMean,
                                                         resultRunningVariance,
                                                         epsilon,
                                                         resultSaveMean,
                                                         resultSaveInvVariance,
                                                         activDesc);
}

extern "C" miopenStatus_t
miopenBatchNormForwardTrainingActivation_V2(miopenHandle_t handle,
                                            miopenBatchNormMode_t bn_mode,
                                            void* alpha,
                                            void* beta,
                                            const miopenTensorDescriptor_t xDesc,
                                            const void* x,
                                            const miopenTensorDescriptor_t yDesc,
                                            void* y,
                                            const miopenTensorDescriptor_t scaleDesc,
                                            const miopenTensorDescriptor_t biasVarDesc,
                                            const miopenTensorDescriptor_t savedMeanDesc,
                                            const miopenTensorDescriptor_t savedVarDesc,
                                            void* bnScale,
                                            void* bnBias,
                                            double expAvgFactor,
                                            const void* prevResultRunningMean,
                                            const void* prevResultRunningVariance,
                                            void* nextResultRunningMean,
                                            void* nextResultRunningVariance,
                                            double epsilon,
                                            void* resultSaveMean,
                                            void* resultSaveInvVariance,
                                            const miopenActivationDescriptor_t activDesc)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormForwardTrainingActivation_V2,
        ::miopen::wrapper::hipdnn::BatchNormForwardTrainingActivation_V2(handle,
                                                                         bn_mode,
                                                                         alpha,
                                                                         beta,
                                                                         xDesc,
                                                                         x,
                                                                         yDesc,
                                                                         y,
                                                                         scaleDesc,
                                                                         biasVarDesc,
                                                                         savedMeanDesc,
                                                                         savedVarDesc,
                                                                         bnScale,
                                                                         bnBias,
                                                                         expAvgFactor,
                                                                         prevResultRunningMean,
                                                                         prevResultRunningVariance,
                                                                         nextResultRunningMean,
                                                                         nextResultRunningVariance,
                                                                         epsilon,
                                                                         resultSaveMean,
                                                                         resultSaveInvVariance,
                                                                         activDesc));
    return miopenBatchNormForwardTrainingActivation_V2_impl(handle,
                                                            bn_mode,
                                                            alpha,
                                                            beta,
                                                            xDesc,
                                                            x,
                                                            yDesc,
                                                            y,
                                                            scaleDesc,
                                                            biasVarDesc,
                                                            savedMeanDesc,
                                                            savedVarDesc,
                                                            bnScale,
                                                            bnBias,
                                                            expAvgFactor,
                                                            prevResultRunningMean,
                                                            prevResultRunningVariance,
                                                            nextResultRunningMean,
                                                            nextResultRunningVariance,
                                                            epsilon,
                                                            resultSaveMean,
                                                            resultSaveInvVariance,
                                                            activDesc);
}

extern "C" miopenStatus_t
miopenBatchNormalizationForwardInference(miopenHandle_t handle,
                                         miopenBatchNormMode_t bn_mode,
                                         void* alpha,
                                         void* beta,
                                         const miopenTensorDescriptor_t xDesc,
                                         const void* x,
                                         const miopenTensorDescriptor_t yDesc,
                                         void* y,
                                         const miopenTensorDescriptor_t bnScaleBiasMeanVarDesc,
                                         void* bnScale,
                                         void* bnBias,
                                         void* estimatedMean,
                                         void* estimatedVariance,
                                         double epsilon)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormalizationForwardInference,
        ::miopen::wrapper::hipdnn::BatchNormalizationForwardInference(handle,
                                                                      bn_mode,
                                                                      alpha,
                                                                      beta,
                                                                      xDesc,
                                                                      x,
                                                                      yDesc,
                                                                      y,
                                                                      bnScaleBiasMeanVarDesc,
                                                                      bnScale,
                                                                      bnBias,
                                                                      estimatedMean,
                                                                      estimatedVariance,
                                                                      epsilon));
    return miopenBatchNormalizationForwardInference_impl(handle,
                                                         bn_mode,
                                                         alpha,
                                                         beta,
                                                         xDesc,
                                                         x,
                                                         yDesc,
                                                         y,
                                                         bnScaleBiasMeanVarDesc,
                                                         bnScale,
                                                         bnBias,
                                                         estimatedMean,
                                                         estimatedVariance,
                                                         epsilon);
}

extern "C" miopenStatus_t
miopenBatchNormalizationForwardInference_V2(miopenHandle_t handle,
                                            miopenBatchNormMode_t bn_mode,
                                            void* alpha,
                                            void* beta,
                                            const miopenTensorDescriptor_t xDesc,
                                            const void* x,
                                            const miopenTensorDescriptor_t yDesc,
                                            void* y,
                                            const miopenTensorDescriptor_t scaleDesc,
                                            const miopenTensorDescriptor_t biasDesc,
                                            const miopenTensorDescriptor_t estMeanDesc,
                                            const miopenTensorDescriptor_t estVarianceDesc,
                                            void* bnScale,
                                            void* bnBias,
                                            void* estimatedMean,
                                            void* estimatedVariance,
                                            double epsilon)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormalizationForwardInference_V2,
        ::miopen::wrapper::hipdnn::BatchNormalizationForwardInference_V2(handle,
                                                                         bn_mode,
                                                                         alpha,
                                                                         beta,
                                                                         xDesc,
                                                                         x,
                                                                         yDesc,
                                                                         y,
                                                                         scaleDesc,
                                                                         biasDesc,
                                                                         estMeanDesc,
                                                                         estVarianceDesc,
                                                                         bnScale,
                                                                         bnBias,
                                                                         estimatedMean,
                                                                         estimatedVariance,
                                                                         epsilon));
    return miopenBatchNormalizationForwardInference_V2_impl(handle,
                                                            bn_mode,
                                                            alpha,
                                                            beta,
                                                            xDesc,
                                                            x,
                                                            yDesc,
                                                            y,
                                                            scaleDesc,
                                                            biasDesc,
                                                            estMeanDesc,
                                                            estVarianceDesc,
                                                            bnScale,
                                                            bnBias,
                                                            estimatedMean,
                                                            estimatedVariance,
                                                            epsilon);
}

extern "C" miopenStatus_t miopenBatchNormalizationForwardInferenceInvVariance(
    miopenHandle_t handle,
    miopenBatchNormMode_t bn_mode,
    void* alpha,
    void* beta,
    const miopenTensorDescriptor_t xDesc,
    const void* x,
    const miopenTensorDescriptor_t yDesc,
    void* y,
    const miopenTensorDescriptor_t scaleDesc,
    const miopenTensorDescriptor_t biasDesc,
    const miopenTensorDescriptor_t estMeanDesc,
    const miopenTensorDescriptor_t estInvVarianceDesc,
    void* bnScale,
    void* bnBias,
    void* estimatedMean,
    void* estimatedInvVariance)
{
    MIOPEN_WRAPPER_FORWARD(miopenBatchNormalizationForwardInferenceInvVariance,
                           ::miopen::wrapper::hipdnn::BatchNormalizationForwardInferenceInvVariance(
                               handle,
                               bn_mode,
                               alpha,
                               beta,
                               xDesc,
                               x,
                               yDesc,
                               y,
                               scaleDesc,
                               biasDesc,
                               estMeanDesc,
                               estInvVarianceDesc,
                               bnScale,
                               bnBias,
                               estimatedMean,
                               estimatedInvVariance));
    return miopenBatchNormalizationForwardInferenceInvVariance_impl(handle,
                                                                    bn_mode,
                                                                    alpha,
                                                                    beta,
                                                                    xDesc,
                                                                    x,
                                                                    yDesc,
                                                                    y,
                                                                    scaleDesc,
                                                                    biasDesc,
                                                                    estMeanDesc,
                                                                    estInvVarianceDesc,
                                                                    bnScale,
                                                                    bnBias,
                                                                    estimatedMean,
                                                                    estimatedInvVariance);
}

extern "C" miopenStatus_t miopenBatchNormForwardInferenceActivationInvVariance(
    miopenHandle_t handle,
    miopenBatchNormMode_t bn_mode,
    void* alpha,
    void* beta,
    const miopenTensorDescriptor_t xDesc,
    const void* x,
    const miopenTensorDescriptor_t yDesc,
    void* y,
    const miopenTensorDescriptor_t scaleDesc,
    const miopenTensorDescriptor_t biasDesc,
    const miopenTensorDescriptor_t estMeanDesc,
    const miopenTensorDescriptor_t estInvVarianceDesc,
    void* bnScale,
    void* bnBias,
    void* estimatedMean,
    void* estimatedInvVariance,
    const miopenActivationDescriptor_t activDesc)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormForwardInferenceActivationInvVariance,
        ::miopen::wrapper::hipdnn::BatchNormForwardInferenceActivationInvVariance(
            handle,
            bn_mode,
            alpha,
            beta,
            xDesc,
            x,
            yDesc,
            y,
            scaleDesc,
            biasDesc,
            estMeanDesc,
            estInvVarianceDesc,
            bnScale,
            bnBias,
            estimatedMean,
            estimatedInvVariance,
            activDesc));
    return miopenBatchNormForwardInferenceActivationInvVariance_impl(handle,
                                                                     bn_mode,
                                                                     alpha,
                                                                     beta,
                                                                     xDesc,
                                                                     x,
                                                                     yDesc,
                                                                     y,
                                                                     scaleDesc,
                                                                     biasDesc,
                                                                     estMeanDesc,
                                                                     estInvVarianceDesc,
                                                                     bnScale,
                                                                     bnBias,
                                                                     estimatedMean,
                                                                     estimatedInvVariance,
                                                                     activDesc);
}

extern "C" miopenStatus_t
miopenBatchNormForwardInferenceActivation(miopenHandle_t handle,
                                          miopenBatchNormMode_t bn_mode,
                                          void* alpha,
                                          void* beta,
                                          const miopenTensorDescriptor_t xDesc,
                                          const void* x,
                                          const miopenTensorDescriptor_t yDesc,
                                          void* y,
                                          const miopenTensorDescriptor_t scaleDesc,
                                          const miopenTensorDescriptor_t biasDesc,
                                          const miopenTensorDescriptor_t estMeanDesc,
                                          const miopenTensorDescriptor_t estVarianceDesc,
                                          void* bnScale,
                                          void* bnBias,
                                          void* estimatedMean,
                                          void* estimatedVariance,
                                          double epsilon,
                                          const miopenActivationDescriptor_t activDesc)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormForwardInferenceActivation,
        ::miopen::wrapper::hipdnn::BatchNormForwardInferenceActivation(handle,
                                                                       bn_mode,
                                                                       alpha,
                                                                       beta,
                                                                       xDesc,
                                                                       x,
                                                                       yDesc,
                                                                       y,
                                                                       scaleDesc,
                                                                       biasDesc,
                                                                       estMeanDesc,
                                                                       estVarianceDesc,
                                                                       bnScale,
                                                                       bnBias,
                                                                       estimatedMean,
                                                                       estimatedVariance,
                                                                       epsilon,
                                                                       activDesc));
    return miopenBatchNormForwardInferenceActivation_impl(handle,
                                                          bn_mode,
                                                          alpha,
                                                          beta,
                                                          xDesc,
                                                          x,
                                                          yDesc,
                                                          y,
                                                          scaleDesc,
                                                          biasDesc,
                                                          estMeanDesc,
                                                          estVarianceDesc,
                                                          bnScale,
                                                          bnBias,
                                                          estimatedMean,
                                                          estimatedVariance,
                                                          epsilon,
                                                          activDesc);
}

extern "C" miopenStatus_t
miopenBatchNormalizationBackward(miopenHandle_t handle,
                                 miopenBatchNormMode_t bn_mode,
                                 const void* alphaDataDiff,
                                 const void* betaDataDiff,
                                 const void* alphaParamDiff,
                                 const void* betaParamDiff,
                                 const miopenTensorDescriptor_t xDesc,
                                 const void* x,
                                 const miopenTensorDescriptor_t dyDesc,
                                 const void* dy,
                                 const miopenTensorDescriptor_t dxDesc,
                                 void* dx,
                                 const miopenTensorDescriptor_t bnScaleBiasDiffDesc,
                                 const void* bnScale,
                                 void* resultBnScaleDiff,
                                 void* resultBnBiasDiff,
                                 double epsilon,
                                 const void* savedMean,
                                 const void* savedInvVariance)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormalizationBackward,
        ::miopen::wrapper::hipdnn::BatchNormalizationBackward(handle,
                                                              bn_mode,
                                                              alphaDataDiff,
                                                              betaDataDiff,
                                                              alphaParamDiff,
                                                              betaParamDiff,
                                                              xDesc,
                                                              x,
                                                              dyDesc,
                                                              dy,
                                                              dxDesc,
                                                              dx,
                                                              bnScaleBiasDiffDesc,
                                                              bnScale,
                                                              resultBnScaleDiff,
                                                              resultBnBiasDiff,
                                                              epsilon,
                                                              savedMean,
                                                              savedInvVariance));
    return miopenBatchNormalizationBackward_impl(handle,
                                                 bn_mode,
                                                 alphaDataDiff,
                                                 betaDataDiff,
                                                 alphaParamDiff,
                                                 betaParamDiff,
                                                 xDesc,
                                                 x,
                                                 dyDesc,
                                                 dy,
                                                 dxDesc,
                                                 dx,
                                                 bnScaleBiasDiffDesc,
                                                 bnScale,
                                                 resultBnScaleDiff,
                                                 resultBnBiasDiff,
                                                 epsilon,
                                                 savedMean,
                                                 savedInvVariance);
}

extern "C" miopenStatus_t
miopenBatchNormalizationBackward_V2(miopenHandle_t handle,
                                    miopenBatchNormMode_t bn_mode,
                                    const void* alphaDataDiff,
                                    const void* betaDataDiff,
                                    const void* alphaParamDiff,
                                    const void* betaParamDiff,
                                    const miopenTensorDescriptor_t xDesc,
                                    const void* x,
                                    const miopenTensorDescriptor_t dyDesc,
                                    const void* dy,
                                    const miopenTensorDescriptor_t dxDesc,
                                    void* dx,
                                    const miopenTensorDescriptor_t scaleDesc,
                                    const miopenTensorDescriptor_t biasDesc,
                                    const miopenTensorDescriptor_t savedMeanDesc,
                                    const miopenTensorDescriptor_t savedVarDesc,
                                    const void* bnScale,
                                    void* resultBnScaleDiff,
                                    void* resultBnBiasDiff,
                                    double epsilon,
                                    const void* savedMean,
                                    const void* savedInvVariance)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenBatchNormalizationBackward_V2,
        ::miopen::wrapper::hipdnn::BatchNormalizationBackward_V2(handle,
                                                                 bn_mode,
                                                                 alphaDataDiff,
                                                                 betaDataDiff,
                                                                 alphaParamDiff,
                                                                 betaParamDiff,
                                                                 xDesc,
                                                                 x,
                                                                 dyDesc,
                                                                 dy,
                                                                 dxDesc,
                                                                 dx,
                                                                 scaleDesc,
                                                                 biasDesc,
                                                                 savedMeanDesc,
                                                                 savedVarDesc,
                                                                 bnScale,
                                                                 resultBnScaleDiff,
                                                                 resultBnBiasDiff,
                                                                 epsilon,
                                                                 savedMean,
                                                                 savedInvVariance));
    return miopenBatchNormalizationBackward_V2_impl(handle,
                                                    bn_mode,
                                                    alphaDataDiff,
                                                    betaDataDiff,
                                                    alphaParamDiff,
                                                    betaParamDiff,
                                                    xDesc,
                                                    x,
                                                    dyDesc,
                                                    dy,
                                                    dxDesc,
                                                    dx,
                                                    scaleDesc,
                                                    biasDesc,
                                                    savedMeanDesc,
                                                    savedVarDesc,
                                                    bnScale,
                                                    resultBnScaleDiff,
                                                    resultBnBiasDiff,
                                                    epsilon,
                                                    savedMean,
                                                    savedInvVariance);
}

extern "C" miopenStatus_t
miopenBatchNormBackwardActivation(miopenHandle_t handle,
                                  miopenBatchNormMode_t bn_mode,
                                  const void* alphaDataDiff,
                                  const void* betaDataDiff,
                                  const void* alphaParamDiff,
                                  const void* betaParamDiff,
                                  const miopenTensorDescriptor_t xDesc,
                                  const void* x,
                                  const miopenTensorDescriptor_t dyDesc,
                                  const void* dy,
                                  const miopenTensorDescriptor_t dxDesc,
                                  void* dx,
                                  const miopenTensorDescriptor_t scaleDesc,
                                  const miopenTensorDescriptor_t biasDesc,
                                  const miopenTensorDescriptor_t savedMeanDesc,
                                  const miopenTensorDescriptor_t savedVarianceDesc,
                                  const void* bnScale,
                                  const void* bnBias,
                                  void* resultBnScaleDiff,
                                  void* resultBnBiasDiff,
                                  double epsilon,
                                  const void* savedMean,
                                  const void* savedInvVariance,
                                  const miopenActivationDescriptor_t activDesc)
{
    MIOPEN_WRAPPER_FORWARD(miopenBatchNormBackwardActivation,
                           ::miopen::wrapper::hipdnn::BatchNormBackwardActivation(handle,
                                                                                  bn_mode,
                                                                                  alphaDataDiff,
                                                                                  betaDataDiff,
                                                                                  alphaParamDiff,
                                                                                  betaParamDiff,
                                                                                  xDesc,
                                                                                  x,
                                                                                  dyDesc,
                                                                                  dy,
                                                                                  dxDesc,
                                                                                  dx,
                                                                                  scaleDesc,
                                                                                  biasDesc,
                                                                                  savedMeanDesc,
                                                                                  savedVarianceDesc,
                                                                                  bnScale,
                                                                                  bnBias,
                                                                                  resultBnScaleDiff,
                                                                                  resultBnBiasDiff,
                                                                                  epsilon,
                                                                                  savedMean,
                                                                                  savedInvVariance,
                                                                                  activDesc));
    return miopenBatchNormBackwardActivation_impl(handle,
                                                  bn_mode,
                                                  alphaDataDiff,
                                                  betaDataDiff,
                                                  alphaParamDiff,
                                                  betaParamDiff,
                                                  xDesc,
                                                  x,
                                                  dyDesc,
                                                  dy,
                                                  dxDesc,
                                                  dx,
                                                  scaleDesc,
                                                  biasDesc,
                                                  savedMeanDesc,
                                                  savedVarianceDesc,
                                                  bnScale,
                                                  bnBias,
                                                  resultBnScaleDiff,
                                                  resultBnBiasDiff,
                                                  epsilon,
                                                  savedMean,
                                                  savedInvVariance,
                                                  activDesc);
}

extern "C" miopenStatus_t
miopenConvolutionBiasActivationForward(miopenHandle_t handle,
                                       const void* alpha1,
                                       const miopenTensorDescriptor_t xDesc,
                                       const void* x,
                                       const miopenTensorDescriptor_t wDesc,
                                       const void* w,
                                       const miopenConvolutionDescriptor_t convDesc,
                                       miopenConvFwdAlgorithm_t algo,
                                       void* workspace,
                                       size_t workspaceSizeInBytes,
                                       const void* alpha2,
                                       const miopenTensorDescriptor_t zDesc,
                                       const void* z,
                                       const miopenTensorDescriptor_t biasDesc,
                                       const void* bias,
                                       const miopenActivationDescriptor_t activationDesc,
                                       const miopenTensorDescriptor_t yDesc,
                                       void* y)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenConvolutionBiasActivationForward,
        ::miopen::wrapper::hipdnn::ConvolutionBiasActivationForward(handle,
                                                                    alpha1,
                                                                    xDesc,
                                                                    x,
                                                                    wDesc,
                                                                    w,
                                                                    convDesc,
                                                                    algo,
                                                                    workspace,
                                                                    workspaceSizeInBytes,
                                                                    alpha2,
                                                                    zDesc,
                                                                    z,
                                                                    biasDesc,
                                                                    bias,
                                                                    activationDesc,
                                                                    yDesc,
                                                                    y));
    return miopenConvolutionBiasActivationForward_impl(handle,
                                                       alpha1,
                                                       xDesc,
                                                       x,
                                                       wDesc,
                                                       w,
                                                       convDesc,
                                                       algo,
                                                       workspace,
                                                       workspaceSizeInBytes,
                                                       alpha2,
                                                       zDesc,
                                                       z,
                                                       biasDesc,
                                                       bias,
                                                       activationDesc,
                                                       yDesc,
                                                       y);
}

extern "C" miopenStatus_t miopenPoolingForward(miopenHandle_t handle,
                                               const miopenPoolingDescriptor_t poolDesc,
                                               const void* alpha,
                                               const miopenTensorDescriptor_t xDesc,
                                               const void* x,
                                               const void* beta,
                                               const miopenTensorDescriptor_t yDesc,
                                               void* y,
                                               bool do_backward,
                                               void* workSpace,
                                               size_t workSpaceSize)
{
    MIOPEN_WRAPPER_FORWARD(miopenPoolingForward,
                           ::miopen::wrapper::hipdnn::PoolingForward(handle,
                                                                     poolDesc,
                                                                     alpha,
                                                                     xDesc,
                                                                     x,
                                                                     beta,
                                                                     yDesc,
                                                                     y,
                                                                     do_backward,
                                                                     workSpace,
                                                                     workSpaceSize));
    return miopenPoolingForward_impl(
        handle, poolDesc, alpha, xDesc, x, beta, yDesc, y, do_backward, workSpace, workSpaceSize);
}

extern "C" miopenStatus_t miopenPoolingBackward(miopenHandle_t handle,
                                                const miopenPoolingDescriptor_t poolDesc,
                                                const void* alpha,
                                                const miopenTensorDescriptor_t yDesc,
                                                const void* y,
                                                const miopenTensorDescriptor_t dyDesc,
                                                const void* dy,
                                                const miopenTensorDescriptor_t xDesc,
                                                const void* x,
                                                const void* beta,
                                                const miopenTensorDescriptor_t dxDesc,
                                                void* dx,
                                                void* workSpace)
{
    MIOPEN_WRAPPER_FORWARD(
        miopenPoolingBackward,
        ::miopen::wrapper::hipdnn::PoolingBackward(
            handle, poolDesc, alpha, yDesc, y, dyDesc, dy, xDesc, x, beta, dxDesc, dx, workSpace));
    return miopenPoolingBackward_impl(
        handle, poolDesc, alpha, yDesc, y, dyDesc, dy, xDesc, x, beta, dxDesc, dx, workSpace);
}
