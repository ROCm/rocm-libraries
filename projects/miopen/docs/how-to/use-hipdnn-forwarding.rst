.. meta::
  :description: Build MIOpen with hipDNN forwarding support, turn it on and off, choose which convolution and batch normalization functions are forwarded, and diagnose forwarded calls that fail
  :keywords: MIOpen, ROCm, API, documentation, hipDNN, forwarding, convolution, batch normalization

********************************************************************
Use hipDNN forwarding in MIOpen
********************************************************************

`hipDNN <https://rocm.docs.amd.com/projects/hipdnn/en/latest/>`_ is a separate ROCm library that
runs deep learning operations. *Forwarding* means that MIOpen passes a call to one of its
convolution or batch normalization functions to hipDNN instead of running it itself. Your program
still calls the MIOpen API and links against ``libMIOpen.so``; MIOpen picks the route once per
function.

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

.. _hipdnn-forwarding-batchnorm:

Batch normalization
===================

Where MIOpen rejects a batch normalization call, the forwarded call returns the same status, and a
forwarded call that runs gives MIOpen's results to rounding, not bit for bit. ``alpha``, ``beta``,
``dscale`` and ``dbias`` must not be null: MIOpen doesn't check them, and a forwarded call returns
``miopenStatusBadParm``.

hipDNN runs some calls differently from MIOpen, without changing the result:

* Per-activation mode runs as spatial batch normalization over every element of a sample.
* Backward without the saved mean and inverse variance first computes them.
* Inference without the estimated mean and variance runs training, as MIOpen does. It is declined
  wherever training is.

The calls in this table return ``miopenStatusUnsupportedOp`` instead of running. To run one of
these functions in MIOpen, add it to ``MIOPEN_DISABLE_HIPDNN_FOR``.

.. list-table::
    :header-rows: 1
    :widths: 50,50

    * - **Declined call**
      - **Reason**

    * - Per-activation mode (``miopenBNPerActivation``) with any activation other than
        ``miopenActivationPASTHRU``
      - MIOpen's per-activation kernels ignore the activation
        (`#15445 <https://github.com/ROCm/rocm-libraries/issues/15445>`_), so there is no result to
        match.

    * - Tensors that are not packed, or ``y``, ``dy`` or ``dx`` in a different shape or layout
        from ``x``
      - hipDNN's batch normalization needs packed data tensors in one shape and layout.

    * - ``scale``, ``bias`` or the statistics not shaped ``{1, C, 1, ...}``, or
        ``{1, C, H, W, ...}`` in per-activation mode
      - hipDNN keeps one value per channel.

    * - Dimensions or strides above ``INT_MAX``, or a vectorized tensor layout
      - hipDNN can't describe these tensors.

    * - Training, backward, or inference without estimates, on a handle whose tuning policy
        (``miopenSetTuningPolicy``) is ``miopenTuningPolicySearchDbUpdate`` or
        ``miopenTuningPolicyDbClean``
      - hipDNN runs batch normalization on a MIOpen handle of its own, and can set its tuning policy
        only to ``miopenTuningPolicyNone`` or ``miopenTuningPolicySearch``.
        ``miopenTuningPolicyDbUpdate`` changes nothing for batch normalization, so it runs as
        ``miopenTuningPolicyNone``.

    * - The same calls under ``miopenTuningPolicySearch`` while ``MIOPEN_FIND_ENFORCE`` is
        ``DB_UPDATE``, ``SEARCH_DB_UPDATE`` or ``DB_CLEAN``, or under
        ``miopenTuningPolicyDbUpdate`` while it is ``SEARCH``, ``SEARCH_DB_UPDATE``, ``DB_CLEAN``
        or a value MIOpen can't parse
      - MIOpen lets the handle's tuning policy win over ``MIOPEN_FIND_ENFORCE``. The handle hipDNN
        uses lets the variable win, so the call would run with different tuning.

    * - The same calls under ``miopenTuningPolicySearch``, when no hipDNN engine can tune the
        problem
      - Any other engine would run the problem untuned.

Inference with the estimates and per-activation mode have nothing to tune, so the tuning policy
doesn't affect them, as in MIOpen.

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
