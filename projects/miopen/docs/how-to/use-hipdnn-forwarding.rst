.. meta::
  :description: Build MIOpen with hipDNN forwarding support, turn it on and off, choose which functions are forwarded, and diagnose forwarded calls that fail
  :keywords: MIOpen, ROCm, API, documentation, hipDNN, forwarding, convolution, batch normalization, pooling

********************************************************************
Use hipDNN forwarding in MIOpen
********************************************************************

`hipDNN <https://rocm.docs.amd.com/projects/hipdnn/en/latest/>`_ is a separate ROCm library that
runs deep learning operations. *Forwarding* means that MIOpen passes a call to one of its
convolution, batch normalization and pooling functions to hipDNN instead of running it
itself. Your program still calls the MIOpen API and links against ``libMIOpen.so``; MIOpen picks
the route once per function.

With forwarding, you can run an existing application on hipDNN without changing or recompiling it.
You can also keep selected functions in MIOpen, so you can try hipDNN one function at a time and go
back to MIOpen by changing an environment variable.

.. note::

  In this release, hipDNN forwarding is a preview feature and is off by default. Only the
  functions listed in :ref:`hipdnn-forwarded-functions` are forwarded.

To use forwarding, you will:

#. :ref:`Build MIOpen with forwarding support <hipdnn-forwarding-build>`.
#. :ref:`Make hipDNN available <hipdnn-forwarding-make-available>` to the program that runs.
#. :ref:`Turn forwarding on <hipdnn-forwarding-turn-on>`.
#. Optionally, :ref:`check where each function runs <hipdnn-forwarding-check>`.
#. Optionally, :ref:`keep some functions in MIOpen <hipdnn-forwarding-keep>`.

When you finish, MIOpen prints a line starting with ``[MIOpen] MIOPEN_HIPDNN_FORWARDING=`` to
``stderr`` at startup. At ``MIOPEN_LOG_LEVEL=6``, each forwarded function's routing line shows
``route=hipdnn``. If a call fails, see :ref:`hipdnn-forwarding-tell-apart`.

How forwarding is controlled
============================

Forwarding has one build setting and two run-time settings:

.. list-table::
    :header-rows: 1
    :widths: 35,15,50

    * - **Setting**
      - **Default**
      - **What it does**

    * - | ``MIOPEN_ENABLE_HIPDNN_WRAPPER``
        | CMake option
      - ``Off``
      - Builds MIOpen with forwarding support.

    * - | ``MIOPEN_HIPDNN_FORWARDING``
        | Environment variable
      - Off
      - Turns forwarding on.

    * - | ``MIOPEN_DISABLE_HIPDNN_FOR``
        | Environment variable
      - Not set
      - Keeps the listed functions in MIOpen, even when forwarding is on.

Keep in mind:

* The environment variables do nothing unless MIOpen was built with
  ``MIOPEN_ENABLE_HIPDNN_WRAPPER=On``. Building with it doesn't turn forwarding on: MIOpen runs
  every call itself until you set ``MIOPEN_HIPDNN_FORWARDING``.
* MIOpen reads the environment variables once per process. Changes take effect the next time your
  program starts, without rebuilding.

.. _hipdnn-forwarded-functions:

Forwarded functions
===================

When forwarding is on, MIOpen passes these functions to hipDNN.

Convolution:

* ``miopenConvolutionForward``
* ``miopenConvolutionBackwardData``
* ``miopenConvolutionBackwardWeights``
* ``miopenConvolutionBiasActivationForward``
* ``miopenPoolingForward``
* ``miopenPoolingBackward``

Batch normalization (see :ref:`hipdnn-forwarding-batchnorm`):

* ``miopenBatchNormalizationForwardTraining``, ``miopenBatchNormalizationForwardTraining_V2`` and
  ``miopenBatchNormalizationForwardTraining_V3``
* ``miopenBatchNormForwardTrainingActivation`` and ``miopenBatchNormForwardTrainingActivation_V2``
* ``miopenBatchNormalizationForwardInference`` and ``miopenBatchNormalizationForwardInference_V2``
* ``miopenBatchNormalizationForwardInferenceInvVariance``
* ``miopenBatchNormForwardInferenceActivation`` and
  ``miopenBatchNormForwardInferenceActivationInvVariance``
* ``miopenBatchNormalizationBackward`` and ``miopenBatchNormalizationBackward_V2``
* ``miopenBatchNormBackwardActivation``

All other MIOpen functions always run in MIOpen. That includes ``miopenDeriveBNTensorDescriptor``,
which only fills in a descriptor, and the batch normalization operators of fusion plans.

.. _hipdnn-forwarding-build:

Build MIOpen with forwarding support
====================================

Build MIOpen with ``-DMIOPEN_ENABLE_HIPDNN_WRAPPER=On``. hipDNN must be installed where CMake can
find it, for example through ``CMAKE_PREFIX_PATH``:

.. code:: shell

   cmake -DMIOPEN_BACKEND=HIP -DMIOPEN_ENABLE_HIPDNN_WRAPPER=On ..

Check that the CMake output includes ``-- MIOPEN_ENABLE_HIPDNN_WRAPPER: ENABLED``. Then build and
install MIOpen as usual. For what this build installs, see :ref:`build-hipdnn-forwarding`.

If your MIOpen already has forwarding support, skip this step. ROCm builds turn the option on by
default.

.. _hipdnn-forwarding-make-available:

Make hipDNN available
=====================

Make sure hipDNN is installed on the machine that runs your program. MIOpen finds it on its own
when ``libhipdnn_backend.so`` is in the same directory as ``libMIOpen.so``, such as
``/opt/rocm/lib``. Otherwise, set ``HIPDNN_BACKEND_LIBRARY_PATH`` to the absolute path of the
directory that holds it:

.. code:: shell

   export HIPDNN_BACKEND_LIBRARY_PATH=/path/to/hipdnn/lib

.. _hipdnn-forwarding-turn-on:

Turn forwarding on
==================

Set ``MIOPEN_HIPDNN_FORWARDING``, then run your program:

.. code:: shell

   export MIOPEN_HIPDNN_FORWARDING=1

``1``, ``on``, and ``enabled`` all work. When forwarding is on, MIOpen prints a line starting with
``[MIOpen] MIOPEN_HIPDNN_FORWARDING=`` to ``stderr``. If the line is missing, MIOpen was built
without forwarding support. An unrecognized value prints a warning and leaves forwarding off.

.. _hipdnn-forwarding-check:

Check where each function runs
==============================

To see where each function runs, also set ``MIOPEN_LOG_LEVEL=6``. The first time each function is
called, MIOpen prints a line like this:

.. code:: text

   [MIOpen] hipDNN routing: miopenConvolutionForward mode=enabled route=hipdnn reason=in-forwarding-set

For all the lines MIOpen prints, see :ref:`logging-hipdnn-forwarding`.

.. _hipdnn-forwarding-keep:

Keep some functions in MIOpen
=============================

To keep some functions in MIOpen while the rest are forwarded, list them in
``MIOPEN_DISABLE_HIPDNN_FOR``, separated by commas:

.. code:: shell

   export MIOPEN_DISABLE_HIPDNN_FOR=miopenConvolutionBackwardData,miopenConvolutionBackwardWeights

Names are case-sensitive. MIOpen warns about, and ignores, any name that isn't a forwarded function.

Each name keeps only that function in MIOpen. For example,
``MIOPEN_DISABLE_HIPDNN_FOR=miopenBatchNormalizationForwardTraining`` doesn't keep
``miopenBatchNormalizationForwardTraining_V2`` or ``miopenBatchNormForwardTrainingActivation`` in
MIOpen. To keep every batch normalization training function in MIOpen, list all five.

Turn forwarding off
===================

Either of these sends every call back to MIOpen the next time your program starts:

* Unset ``MIOPEN_HIPDNN_FORWARDING``, or set it to ``0``:

  .. code:: shell

     export MIOPEN_HIPDNN_FORWARDING=0

* Leave forwarding on, but keep every function in MIOpen:

  .. code:: shell

     export MIOPEN_DISABLE_HIPDNN_FOR='*'

What changes when a call is forwarded
=====================================

* **No automatic fallback.** If hipDNN can't run a problem, the call fails with
  ``miopenStatusUnsupportedOp`` or ``miopenStatusNotImplemented`` instead of running in MIOpen. To
  run that function in MIOpen, add it to ``MIOPEN_DISABLE_HIPDNN_FOR``.
* **hipDNN must load.** If hipDNN can't be loaded, every forwarded call fails with
  ``miopenStatusInternalError``. MIOpen prints the reason once, unless ``MIOPEN_LOG_LEVEL`` hides
  errors.
* **Some calls are declined.** MIOpen doesn't pass these convolution calls to hipDNN, so they fail:

  * grouped convolution whose channel counts don't fit the group count
  * vectorized tensor layouts
  * tensors with a cast type (``miopenSetTensorCastType``)
  * dimensions or strides above ``INT_MAX``. This is a current limit: MIOpen has no public 64-bit
    tensor getter, and some solvers behind hipDNN fail at that size. Run such problems with
    forwarding off, or add the function to ``MIOPEN_DISABLE_HIPDNN_FOR``.
  * anything other than 2D and 3D convolution
  * data types that hipDNN has no convolution for
  * a non-default ``MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL`` or
    ``MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE``
  * ``alpha`` other than 1 or ``beta`` other than 0

  ``miopenConvolutionBiasActivationForward`` also fails for transposed convolution, ``alpha1``
  other than 1, ``alpha2`` other than 0, and any activation other than ReLU. A grouped call to it
  works only where a MIOpen fused solver handles groups (the Composable Kernel ones); elsewhere
  it fails with no engine.

  A plain grouped convolution (forward, backward data or backward weights) on tensors that aren't
  tightly packed also fails. So does one whose tensor has non-standard strides, even on a
  dimension of size 1, such as a batch-1 slice of a wider tensor. The call reaches hipDNN, and the
  MIOpen provider declines it.

  For the batch normalization calls that are declined, see :ref:`hipdnn-forwarding-batchnorm`.
* **The algorithm argument is ignored.** hipDNN picks its own algorithm.
* **Deterministic convolution.** A non-default ``MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC`` asks
  hipDNN to exclude nondeterministic engines. If no deterministic engine can serve the problem,
  the call fails with ``miopenStatusUnsupportedOp``.
* **TF32 math type.** Setting ``MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE`` to ``miopenMathDefault``
  is accepted, but forwarded calls still run in full precision without TF32.
* **Workspace.** Convolution workspace-size, Find, solution, and Immediate calls stay in MIOpen.
  When a forwarded convolution needs more workspace than the caller passed (or none was passed),
  MIOpen prints a one-time warning naming both sizes (unless ``MIOPEN_LOG_LEVEL`` hides errors)
  and runs on a handle-owned buffer allocated with ``hipMalloc`` and kept until ``miopenDestroy``.
  Batch normalization functions have no workspace argument, so every forwarded batch normalization
  call that needs scratch uses that handle-owned buffer without warning. That memory does not come
  from the allocator set with ``miopenSetAllocator``.
* **HIP graph capture.** Run a warm-up call for every handle and shape before calling
  ``hipStreamBeginCapture`` (including any call that uses the handle-owned workspace or batch
  normalization scratch). Cold handles, uncached plans, un-warmed engines without native
  graph-capture support, and workspace growth during capture fail with
  ``miopenStatusUnsupportedOp`` instead of invalidating the capture. Handle-owned buffers used in a
  captured graph are kept alive until ``miopenDestroy`` even if a later call grows the buffer.
  Ensure any earlier eager work on the handle completes before replaying a captured graph, and do
  not replay two captured graphs created on the same handle concurrently on different streams.
* **Device.** A forwarded call runs on the GPU the handle was created on, as MIOpen's own calls
  do, whichever GPU is current when you make the call. This holds for a handle with no stream or
  on the default stream (``hipStreamLegacy`` or ``hipStreamPerThread``). A handle with any other
  stream runs on that stream's GPU. Once a handle has made a forwarded call, don't move it
  between a default stream and a stream on another GPU: the call fails, with
  ``[hipDNN-forwarded]`` in the error string, until you set the stream it last used.
* **Kernel time.** hipDNN runs a forwarded call's kernels on a MIOpen handle of its own. With
  profiling on, ``miopenGetKernelTime`` on your handle doesn't include them: it returns 0, or the
  time of an earlier call that ran in MIOpen. To time a function, add it to
  ``MIOPEN_DISABLE_HIPDNN_FOR``.

* **Pooling.** The pooling descriptor calls and ``miopenPoolingGetWorkSpaceSizeV2`` always run in
  MIOpen, and the workspace you size with them is the one hipDNN fills. A forwarded
  ``miopenPoolingForward`` with ``do_backward`` set writes max-pool indices into that workspace
  at the width of the descriptor's index type, so a later ``miopenPoolingBackward`` reads them,
  whichever of the two MIOpen runs. The one exception is a window with no maximum (every element
  NaN, ``-inf`` or ``-FLT_MAX``): MIOpen stores index 0 for it and hipDNN stores all ones, which
  no image position equals, and in half precision the value differs as well (``-65504`` in
  MIOpen, ``-inf`` in hipDNN). MIOpen never compares the workspace size you pass. A forwarded
  ``miopenPoolingForward`` returns ``miopenStatusBadParm`` when the workspace is smaller than the
  index it must hold; it does not allocate one. These pooling calls are declined as well:

  * max pooling with an index in mask mode (the default for 2D pooling); call
    ``miopenSetPoolingWorkSpaceIndexMode`` with ``miopenPoolingWorkspaceIndexImage``
  * max pooling with an index on NHWC or NDHWC tensors
  * an index type other than ``miopenIndexUint32``: ``miopenIndexUint8`` (the default) is
    forwarded only where an installed hipDNN engine takes an INT8 index. The MIOpen provider's
    resample forward engine does, so a forward call is served when that plugin is loaded. No
    backward engine takes an INT8 index, so ``miopenPoolingBackward`` with it is declined, and
    forward is declined when no such engine is loaded. ``miopenIndexUint16`` and
    ``miopenIndexUint64`` have no hipDNN index type. To forward both directions, call
    ``miopenSetPoolingIndexType`` with ``miopenIndexUint32``
  * tensors that are not packed NCHW, NHWC, NCDHW or NDHWC, or ``y`` of another shape than the one
    ``miopenGetPoolingNdForwardOutputDim`` returns
  * ``x`` and ``y`` (``dx`` and ``dy``) in different layouts
  * ``miopenPoolingBackward`` with ``x``, ``dy`` and ``dx`` in more than one data type, or ``dx``
    not shaped like ``x`` or ``dy`` not shaped like ``y``
  * a ``miopenIndexUint32`` index on an image of more than 2^31-1 positions
  * a window larger than the padded input, and max pooling with a pad of the window or more
  * a workspace, ``x``, ``y``, ``dy`` or ``dx`` pointer that isn't a multiple of 16 bytes, such
    as a workspace cut from the middle of a larger buffer

.. _hipdnn-forwarding-batchnorm:

Batch normalization
============
.. _hipdnn-forwarding-tell-apart:

Tell hipDNN failures apart from MIOpen failures
===============================================

A forwarded call that fails returns an ordinary ``miopenStatus_t``. To tell whether hipDNN caused
the failure:

* ``miopenGetErrorString`` adds ``[hipDNN-forwarded]`` to the start of its message when the status
  is the one the calling thread's last MIOpen call failed with in hipDNN.
* ``miopenGetLastForwardedError`` gives the status of the calling thread's last MIOpen call if that
  call was forwarded and failed, and ``miopenStatusSuccess`` otherwise.

Calling either function doesn't change the result. The next call to any other MIOpen function on
the same thread does.

``miopenGetLastForwardedError`` is a beta API declared in ``<miopen/hipdnn_forwarding.h>``, so
define ``MIOPEN_BETA_API`` before including the header. The header and function exist only in
builds with ``MIOPEN_ENABLE_HIPDNN_WRAPPER=On``. To also build against other MIOpen installations,
check for the header:

.. code:: cpp

  #define MIOPEN_BETA_API
  #include <miopen/miopen.h>
  #if __has_include(<miopen/hipdnn_forwarding.h>)
  #include <miopen/hipdnn_forwarding.h>
  #define HAVE_MIOPEN_FORWARDED_ERROR 1
  #endif

  miopenStatus_t status = miopenConvolutionForward(/* ... */);
  #ifdef HAVE_MIOPEN_FORWARDED_ERROR
  miopenStatus_t forwarded = miopenStatusSuccess;
  miopenGetLastForwardedError(&forwarded);
  if(forwarded != miopenStatusSuccess)
  {
      // The call was forwarded to hipDNN and failed there.
  }
  #endif

A program built this way can fail to load, or fail on its first call to
``miopenGetLastForwardedError``, if it runs against a ``libMIOpen.so`` built without forwarding
support. To work with both without rebuilding, look the function up at run time with ``dlsym``.
