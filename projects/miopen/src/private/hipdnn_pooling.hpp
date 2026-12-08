// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// The hipDNN side of the wrapper's dispatch seam for pooling. wrapper.cpp calls
// one of these when routing.hpp resolves an entry point to Route::Hipdnn; each
// takes exactly the public entry point's argument list and returns exactly what
// the public entry point would.
//
// These functions never touch MIOpen internals. Everything they need about a
// descriptor is read back through the public getters declared in miopen_impl.h.
// The descriptor calls and the workspace-size queries are not forwarded.
//
// Compiled only into the public wrapper library; never installed.
#pragma once

#include <miopen/miopen.h>

#include <cstddef>

namespace miopen {
namespace wrapper {
namespace hipdnn {

// The forwarded pooling entry points.
//
// Where MIOpen rejects a call, the forwarded call returns the same status in the
// same order. MIOpen checks, after dereferencing the handle and the descriptors:
// 1. miopenStatusBadParm for a null handle or descriptor.
// 2. miopenStatusUnknownError unless alpha is 1 and beta is 0.
// 3. miopenStatusUnknownError unless x (forward) or dy (backward) has 4 or 5
//    dimensions.
// 4. Forward only: miopenStatusUnknownError for an index type MIOpen does not
//    define. For max pooling with do_backward set, also when the index type
//    cannot count the window (mask mode) or the image (image mode), and when
//    workSpace is null. A null workSpace on max backward is not checked by
//    MIOpen; see below.
// 5. miopenStatusNotImplemented when no MIOpen solver applies: a pooling mode
//    MIOpen does not know, x or y not FLOAT, HALF or BFLOAT16, x and y of
//    different types, or max pooling backward in mask mode on 5-D tensors.
// 6. Backward only: miopenStatusUnknownError for an index type MIOpen does not
//    define, once a solver applies, for every pooling mode.
//
// The wrapper also returns miopenStatusBadParm where MIOpen would read or write
// out of bounds or dereference null, so there is no MIOpen status to match:
// - a pooling descriptor whose dimension count is not two below the tensors'. MIOpen does not
//   check it: a smaller descriptor is read out of bounds, a larger one in bounds with its
//   leading entries taken as the spatial ones. On forward this comes after the index checks
//   above, so a call with both faults gets MIOpen's status;
// - a null alpha, beta, x, y, dy or dx, or a null workSpace on max pooling
//   backward;
// - a window or stride below 1, or a negative pad;
// - forward of max pooling with do_backward set, and a workSpaceSize below
//   y's element count times the index width. MIOpen never compares the size it
//   is given and overruns the buffer. The index is the only thing the wrapper
//   writes to the workspace.
//
// Where hipDNN cannot express a problem that MIOpen accepts, the call fails with
// miopenStatusUnsupportedOp. MIOpen does not run the call instead. The caller can
// thus tell that forwarding did not happen. miopenGetErrorString adds a
// "[hipDNN-forwarded]" prefix. The reason goes to stderr unless MIOPEN_LOG_LEVEL
// hides errors. The wrapper declines these problems:
// - Tensors that are not packed NCHW, NCDHW, NHWC or NDHWC, that carry a vector
//   length, or whose dims or strides exceed INT_MAX; x and y (dx and dy on
//   backward) in different layouts.
// - A y whose shape is not the one MIOpen derives from x, (in + 2 pad - window) /
//   stride + 1 per spatial dimension. MIOpen does not check y and computes
//   whatever y says. On backward, dx not shaped like x or dy not shaped like y,
//   and x, dy and dx not in one data type.
// - A window larger than the padded input. MIOpen's debug builds assert against
//   it, and its release builds compute one clamped window.
// - Max pooling with a pad of the window or more, which lets a window lie wholly
//   in the padding. Such a window has no maximum, which the paragraph on windows
//   with no maximum below describes.
// - Max pooling with an index (forward with do_backward, and backward), when:
//   - the workspace index mode is mask, the 2-D default. hipDNN's index is the
//     position in the image, which is what miopenPoolingWorkspaceIndexImage
//     stores. A mask index is the position in the window, which hipDNN has no
//     setting to produce.
//   - the tensors are NHWC or NDHWC. MIOpen stores the index in NCHW order, and
//     hipDNN stores it in the layout of y.
//   - the index type is Uint16 or Uint64. hipDNN has no 16-bit integer type, and
//     its frontend takes only INT8 and INT32 as an index.
//   - the index type is Uint8, MIOpen's default. The wrapper describes it to hipDNN
//     as an INT8 tensor and hipDNN's engine selection answers. miopen-provider's
//     resample forward engine takes an INT8 index, so a forward call is served when
//     that plugin is loaded. No backward engine takes INT8 (hip-kernel-provider takes
//     INT32 only), so the plan build fails with "No engine configurations available"
//     and a backward call is declined. Which of the two happens depends on the loaded
//     plugins; an engine that took INT8 would serve it with no change here.
//   - the image has more positions than the index type holds: 255 or more for
//     Uint8, over INT32_MAX for Uint32. MIOpen refuses a forward call whose index type
//     cannot count the positions, so for Uint8 this decline is reached on backward only,
//     where MIOpen checks nothing.
// - A pointer that is not 16-byte aligned: x, y, dy or dx, or the workspace of a
//   call that uses it. MIOpen takes any pointer, so a workspace cut from the
//   middle of a larger buffer is served natively. hipDNN's backend refuses a
//   pointer that is not aligned to what the graph declares, 16 bytes, and the
//   provider declines any graph that declares less.
//
// What a forwarded call writes matches MIOpen's, to rounding for the average
// modes, which MIOpen computes with an approximate reciprocal. Differences that
// the wrapper cannot see from the arguments:
// - A window with no maximum: every element NaN, -inf or -FLT_MAX. The kernels
//   start from different values. MIOpen writes index 0, which makes a native
//   backward add that window's gradient to the image's first position. hipDNN
//   writes an index of all ones, which no position equals, so backward drops it.
//   In fp32 y is the lowest float in both. In half precision MIOpen writes -65504
//   and hipDNN -inf; in bfloat16 both write -inf.
//   (A max-pool window wholly in the padding is the same case, but is declined
//   above, since the arguments show it.)
//
// The index is bound to the caller's workspace, and hipDNN writes it there at the
// width of the descriptor's index type: Uint32 as INT32, and Uint8 as INT8 where an
// engine takes one (forward in miopen-provider, none for backward, see above). A native
// MIOpen backward reads what a forwarded forward wrote, and the reverse, because
// both hold the image position of each window's maximum in the layout of y. No
// scratch is allocated for it. Average pooling reads and writes no workspace.
miopenStatus_t PoolingForward(miopenHandle_t handle,
                              const miopenPoolingDescriptor_t poolDesc,
                              const void* alpha,
                              const miopenTensorDescriptor_t xDesc,
                              const void* x,
                              const void* beta,
                              const miopenTensorDescriptor_t yDesc,
                              void* y,
                              bool do_backward,
                              void* workSpace,
                              size_t workSpaceSize);

miopenStatus_t PoolingBackward(miopenHandle_t handle,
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
                               void* workSpace);

} // namespace hipdnn
} // namespace wrapper
} // namespace miopen
