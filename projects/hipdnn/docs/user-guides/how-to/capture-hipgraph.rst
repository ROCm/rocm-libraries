.. meta::
  :description: How to run hipDNN graphs inside HIP stream capture (hipGraph) and which engines support it.
  :keywords: hipDNN, ROCm, hipGraph, stream capture, hipStreamBeginCapture, SUPPORTS_GRAPH_CAPTURE

.. _capture-hipgraph:

*************************************
Capture hipDNN graphs in a hipGraph
*************************************

HIP stream capture records the work that you submit to a stream and turns it into a hipGraph.
You can then instantiate the hipGraph once and replay it many times. This topic describes how to
capture ``Graph::execute()`` and which hipDNN engines you can capture.

hipDNN has no equivalent of the cuDNN ``populate_cuda_graph`` and ``update_cuda_graph`` calls.
In the cuDNN compatibility shim, both calls return ``GRAPH_NOT_SUPPORTED``. Stream capture is
the only supported way to put hipDNN work in a hipGraph.

hipDNN engines are designed to be capture-capable: they do not allocate memory or synchronize
outside the variant pack and the workspace. This is a design goal, not a support claim. Check
the ``SUPPORTS_GRAPH_CAPTURE`` note (see `Check whether an engine supports capture`_) before you
capture. Engine authors: see `Execution contract for engines
<https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/docs/PluginDevelopment.md#execution-contract-for-engines>`_.

Supported usage
===============

Do all setup before you call ``hipStreamBeginCapture()``:

1. Build the graph and the execution plans.
2. Get the workspace size and allocate the workspace.
3. Allocate every tensor buffer.
4. Set the stream of the hipDNN handle to the stream that you capture.

Inside the capture, call only ``graph.execute(handle, variantPack, workspace)``. Then end the
capture, instantiate the hipGraph, and replay it.

.. code-block:: cpp

   #include <hipdnn_frontend.hpp>

   // Setup, before capture: build the graph, allocate the workspace and all tensor buffers.
   graph->build(*handle);
   int64_t workspaceSize = 0;
   graph->get_workspace_size(workspaceSize);
   void* workspace = nullptr;
   hipMalloc(&workspace, static_cast<size_t>(workspaceSize));
   // ... allocate the tensor buffers and fill the variant pack ...

   hipStream_t stream;
   hipStreamCreate(&stream);
   hipdnn_frontend::setHipdnnHandleStream(handle, stream);

   // Capture only execute().
   hipGraph_t hipGraph;
   hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
   graph->execute(*handle, variantPack, workspace);
   hipStreamEndCapture(stream, &hipGraph);

   hipGraphExec_t hipGraphExec;
   hipGraphInstantiateWithFlags(&hipGraphExec, hipGraph, 0);

   // Replay. The hipGraph holds the device pointers from capture time, so
   // update the input data in place and keep the same pointers.
   hipGraphLaunch(hipGraphExec, stream);
   hipStreamSynchronize(stream);

Replays read and write the device pointers that were in the variant pack at capture time. To
change the input of a replay, write new data to the same buffers. Do not expect a new pointer in
the variant pack to take effect.

A replay also keeps the workspace pointer and the engine's internal state from capture time. For
example, with ``HIPBLASLT_ENGINE`` a replay keeps the pointer to hipBLASLt's synchronization
flags, which belong to the hipBLASLt handle of the hipDNN handle, whichever stream the graph was
captured on. Graphs captured from the same handle, or that share a workspace, must not run at the
same time as each other or as other work on that handle. Order them on one stream, or give each
graph that you replay concurrently its own handle and workspace.

A captured graph uses resources that the plan owns (loaded kernel code and constant data) and
resources of the handle that it was captured on. Keep the plans of the graph, that handle, the
workspace, and every variant-pack buffer alive until the last replay finishes and the
``hipGraphExec_t`` is destroyed. If you destroy any of them earlier, the replay is undefined.

The workspace has undefined contents when ``execute()`` starts.

The capture works in ``hipStreamCaptureModeGlobal`` (the PyTorch default),
``hipStreamCaptureModeThreadLocal``, and ``hipStreamCaptureModeRelaxed``.

Restored execution plans
------------------------

Deserialized execution plans follow the same capture and lifetime rules as freshly built plans:

- Deserialize the plan (via ``Graph::deserialize(handle, data)``,
  ``Graph::deserialize_compiled_plan()``, or
  ``hipdnnBackendCreateAndDeserializeExecutionPlan_ext()``) **before** calling
  ``hipStreamBeginCapture()``, never inside a capture. Deserialization loads
  the saved kernel code objects onto the device.
- Restored plans for ``SUPPORTS_GRAPH_CAPTURE`` engines are capturable on their first
  ``execute()`` with no warm-up run required.
- Do not destroy a restored execution plan while another thread is in a
  ``hipStreamCaptureModeGlobal`` capture. Destroying a restored plan unloads its owned HIP module
  via ``hipModuleUnload()``, which can free device allocations and invalidate an active Global-mode
  capture on another thread (see `Plan build on another thread`_).

Check whether an engine supports capture
========================================

An engine that supports capture reports the ``SUPPORTS_GRAPH_CAPTURE`` behavior note. The note
means that the engine is safe to capture with default settings, that is, with benchmarking off.
The first execution of a plan can be captured.

Get the engine of the active plan, and then read its behavior notes. Use the graph after
``build()``:

.. code-block:: cpp

   int64_t engineId = 0;
   graph->get_execution_plan_engine_id(engineId);

   std::vector<hipdnn_frontend::BehaviorNote> notes;
   auto err = graph->get_behavior_notes_for_engine(engineId, notes);

   const bool capturable
       = err.is_good()
         && std::find(notes.begin(),
                      notes.end(),
                      hipdnn_frontend::BehaviorNote::SUPPORTS_GRAPH_CAPTURE)
                != notes.end();

The Python frontend has the same ``Graph.get_execution_plan_engine_id()`` and
``Graph.get_behavior_notes_for_engine(engine_id)`` methods.

An engine that does not report the note is not tested for capture. It can still work in some
cases. See :ref:`capture-miopen`.

Engines that support capture
----------------------------

These engines report ``SUPPORTS_GRAPH_CAPTURE``. They were verified on gfx950, unless noted:

- Kernel ingestor engines: ``hipkernel:Gfx950AttentionDense``,
  ``hipkernel:Gfx950AttentionUnified2D``, ``hipkernel:Gfx950AttentionUnified3D``,
  ``hipkernel:Gfx942AttentionDense`` (gfx942), ``hipkernel:Gfx942AttentionUnified2D`` (gfx942),
  ``hipkernel:Gfx942AttentionUnified3d`` (gfx942), ``hipkernel:flydsl_rmsnorm``,
  ``hipkernel:flydsl_rmsnorm_bwd``, ``hipkernel:flydsl_sdpa_cdna``,
  ``hipkernel:flydsl_sdpa_cdna_dualwave``, and ``hipkernel:flydsl_sdpa_cdna_decode``.
- RDNA kernel ingestor engines, verified on gfx1201, gfx1250 (``hipkernel:flydsl_sdpa_rdna_decode``),
  and, except ``hipkernel:flydsl_sdpa_aiw``, on gfx1152 on Windows: ``hipkernel:flydsl_sdpa_rdna``,
  ``hipkernel:flydsl_sdpa_rdna_decode``, ``hipkernel:flydsl_sdpa_aiw``,
  ``hipkernel:Gfx1151WmmaAttention``, and ``hipkernel:Gfx1151WmmaAttentionDecode``.
- SDPA backward kernel ingestor engines: ``hipkernel:AttentionGeneralBwd`` (gfx942 and gfx950),
  ``hipkernel:flydsl_sdpa_bwd_merged`` (gfx950), ``hipkernel:flydsl_sdpa_bwd_split`` (gfx950,
  gfx1101, and gfx1250), and on gfx1250: ``hipkernel:flydsl_sdpa_bwd_direct`` and
  ``hipkernel:flydsl_sdpa_bwd_decode``. (``hipkernel:flydsl_sdpa_bwd_selective`` is not yet
  verified by an external graph-capture lane.)
- Convolution kernel ingestor engines: ``hipkernel:Gfx950ConvFwdAot`` (gfx950),
  and ``hipkernel:Gfx950ConvDgradAot`` (gfx950).
- gfx1250 SDPA forward kernel ingestor engines: ``hipkernel:flydsl_sdpa_gfx1250`` and
  ``hipkernel:flydsl_sdpa_gfx1250_prefill``.
- Pure-HIP gfx1250 SDPA kernel ingestor engines: ``hipkernel:gfx1250_sdpa_split_kv`` and
  ``hipkernel:gfx1250_sdpa_grouped_bwd``.
- HIP kernel ingestor engines, each with its own graph-capture lane, verified on gfx90a:
  ``hipkernel:StandalonePointwise``, ``hipkernel:ResampleFwd``, ``hipkernel:ResampleBwd``,
  ``hipkernel:LayernormFwd``, ``hipkernel:LayernormBwd``, ``hipkernel:RmsNormFwd``,
  ``hipkernel:RmsNormBwd``, ``hipkernel:BatchnormInference``, ``hipkernel:BatchnormTraining``,
  ``hipkernel:BatchnormBackward``, and ``hipkernel:PRelu``.
- ``ASM_SDPA_ENGINE``. The forward pass was verified on gfx950 and the backward pass on gfx942.
- ``HIPBLASLT_ENGINE``. Its first ``execute()`` loads the kernel code object, which allocates
  device memory. Capturing that first ``execute()`` succeeds, but it is not allocation-free. A fix
  is pending a hipBLASLt API that loads the code object of the selected GEMM when the plan is
  built.
- ``HIP_FLASH2_ENGINE`` (optional, off by default), verified on gfx942.

The ingestor engines declare the note with the ``supports_graph_capture`` tag in the
``behavior_notes`` field of their engine descriptor.

Engines that are not in this list are not covered by this topic.

What does not work in a capture
===============================

Engine benchmarking
-------------------

When benchmarking is on (the ``global.benchmarking`` knob or ``HIPDNN_FORCE_BENCHMARKING``), the
plan times its candidates on the first ``execute()``. This uses stream and event
synchronization, which is not allowed in a capture. The capture is invalidated, and
``hipStreamEndCapture()`` returns ``hipErrorStreamCaptureInvalidated``.

To use benchmarking with capture, run the plan one time before the capture. The plan keeps the
candidate it chose, and later executions can be captured.

Autotune
--------

``Graph::autotune()`` synchronizes the device, so it fails inside a capture. Call ``autotune()``
before the capture. Then capture ``execute()`` of the plan that autotune chose.

Runtime pass-by-value scalars
-----------------------------

hipDNN reads a runtime pass-by-value scalar from host memory when the plan executes. A captured
graph keeps the value that the scalar had at capture time. If you change the host value later, the
replays do not change. This applies, for example, to a runtime attention scale or a runtime
epsilon. The SDPA backward engines (``hipkernel:flydsl_sdpa_bwd_merged`` and
``hipkernel:flydsl_sdpa_bwd_split``) apply this to a by-value dropout seed and offset: hipDNN reads
them at execute and freezes them into the captured graph, while a seed and offset passed as device
tensors are read by the kernel at replay, so updating the tensors changes the mask.

To avoid a frozen value, use a compile-time constant, or capture the graph again after you change
the value. See :ref:`pass-by-value-tensors`.

Plan build on another thread
----------------------------

In ``hipStreamCaptureModeGlobal``, a device allocation, free or synchronization on any thread of
the process can invalidate a capture that is in progress. Handle creation and destruction on
another thread can therefore invalidate a Global-mode capture whichever engine you use, because
a hipDNN handle creates and destroys the handle of every loaded provider, and the MIOpen and
hipBLASLt provider handles allocate and free device memory. Plan build, applicability queries
and plan destroy can do so for engines that allocate, free or synchronize there. In particular,
deserialized kernel-ingestor plans (including ``hipkernel:flydsl_sdpa_bwd_split``,
``hipkernel:flydsl_sdpa_bwd_direct``, ``hipkernel:flydsl_sdpa_bwd_selective``, and
``hipkernel:flydsl_sdpa_bwd_decode``) unload their code objects with ``hipModuleUnload`` on destroy.
Create the handles and build or deserialize the plans before any thread starts a capture, and
destroy them after the capture ends.

After a failed capture
----------------------

When a capture fails, ``hipStreamEndCapture()`` returns ``hipErrorStreamCaptureInvalidated`` and
ends the capture. On Linux, you can use the same stream and the same handle afterward. On
Windows, the stream can stay in an error state. If this happens, create a new stream and set it
on the handle.

.. _capture-miopen:

MIOpen provider
===============

The MIOpen provider engines (``MIOPEN_ENGINE`` and ``MIOPEN_ENGINE_DETERMINISTIC``) do not report
``SUPPORTS_GRAPH_CAPTURE``, and the capture tests skip them. Capture can work in some cases. Treat
these cases as a conditional workaround, not as support.

A convolution plan chooses its algorithm with MIOpen Find on the first ``execute()``. With the
default find mode (``DYNAMIC_HYBRID``) and an empty find database, Find benchmarks the solvers.
When this happens inside a capture, the capture fails. Capture works when one of these is true:

- You set ``MIOPEN_FIND_MODE=FAST`` before the process starts.
- The user find database already has the entry, for example from an earlier process.
- You ran the plan before the capture.

For some convolutions, MIOpen frees a temporary Find buffer later, on a following call. This was
seen on weight-gradient convolutions. One run before the capture is then not enough, because the
free can fall inside the capture. Run the plan more than once before the capture, and wait
briefly or synchronize the stream between the runs. Or use ``MIOPEN_FIND_MODE=FAST``.

The 2/3-node fused convolution, bias, and activation plans (``miopenCompileFusionPlan``) can
allocate and synchronize when they are built, not when they execute. The MIOpen fused builder
constructs and compiles a fusion plan during the applicability query and again during the plan
build. With the default fusion find mode (``MIOPEN_FIND_MODE_FUSION=FAST``), MIOpen runs its
fusion Find fallback in that compile only when no fusion solver applies to the problem that the
engine builds. The fallback allocates and frees a buffer for each tensor of the plan (weights,
input, output, and bias when present) and synchronizes before each allocation. Problems for which
a fusion solver applies do not run it. The applicability query repeats the compile on every
heuristic query.

The cause is the build stage, not the first execute of a fresh plan, so running the plan before
the capture does not avoid it. Keep applicability queries and plan builds outside any capture, and
see `Plan build on another thread`_ for the effect on a capture of another thread. By contrast,
4/5-node conv-residual-bias-ReLU plans (``MiopenConvFwdBiasResAddActivPlan``) call
``miopenConvolutionBiasActivationForward`` inside ``execute()``, which performs first-execution
``FusionPlanDescriptor::Compile`` and lazy CK plugin ``dlopen``; capture succeeds on a cold
CK-applicable ``FAST`` path, but fails under ``MIOPEN_FIND_MODE_FUSION=NORMAL``/``HYBRID`` or on
a CK fallback that invokes ``Find`` with temporary device allocations and event synchronization
(run eagerly before capture or keep ``FAST``). The batchnorm inference plans are not affected and
were captured on the first execution with no extra setup.

Test an engine with the integration tests
=========================================

The provider integration tests have two opt-in flags. ``--graph-capture`` makes each verified
test capture one more execution of the plan into a hipGraph, replay it, and compare the result
with the reference. ``--graph-capture-first-execute`` captures the first execute of a freshly
built plan in each stream capture mode (Global, ThreadLocal, Relaxed) and fails the test if free
device memory changes across the captured ``execute()``. Only this flag measures free device
memory; the query covers the whole device, so another process on the same GPU can change it.
Each engine in the list above that has a provider test lane also has a graph-capture lane, which
runs a few quick test cases with ``--graph-capture`` in the standard, comprehensive and full test
tiers. Each hip-kernel-provider engine that has a graph-capture lane also has a first-execute
lane. The ``HIPBLASLT_ENGINE`` has none, because its first ``execute()`` loads its code object.
Each flag needs a GPU. For the full description and the other options, see
``dnn-providers/integration-tests/docs/running-tests.md`` in the repository.
