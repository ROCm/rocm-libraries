// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/*! \file
 *  \brief Experimental feature GEMM_A2A: a GEMM fused with an all-to-all across the ranks of a
 *  device communicator, as an epilogue that redistributes D or a prologue that gathers B.
 *
 *  Contract tests: clients/tests/src/experimental/contract_gemm_a2a_gtest.cpp.
 */

#pragma once

#ifndef HIPBLASLT_EXPERIMENTAL_ENUM_BIT
#error "include <hipblaslt/hipblaslt-experimental.h> instead"
#endif

/*! \ingroup experimental_module
 *  \brief Revision of experimental feature GEMM_A2A declared in this header.
 *
 *  Incremented on every breaking change to the feature: a removed declaration, a function or
 *  type replaced by a renamed version, a retired enumerator, or a changed contract test.
 *  Additions do not increment it. tools/scripts/check_experimental_api.py enforces this.
 */
#define HIPBLASLT_EXPERIMENTAL_GEMM_A2A 3

#ifdef __cplusplus
extern "C" {
#endif

/*! \ingroup experimental_module
 *  \brief Matmul descriptor attribute: attach a fused epilogue to this matmul.
 *
 *  \details
 *  Pass it to ``hipblasLtMatmulDescSetAttribute`` and ``hipblasLtMatmulDescGetAttribute``. The
 *  value is a ``hipblasLtExperimentalFusionDescriptor_t`` built with
 *  ``hipblasLtExperimentalFusionCreate`` / ``hipblasLtExperimentalFusionAddEpilogue`` /
 *  ``hipblasLtExperimentalFusionSetAttribute``. The descriptor is referenced, not copied, so it
 *  must outlive every matmul call that uses this matmul descriptor. Required parameters are
 *  validated when the matmul runs: ``hipblasLtMatmulAlgoGetHeuristic`` and ``hipblasLtMatmul``
 *  reject a descriptor whose selected stages are incomplete. Set the value to NULL to detach.
 *  Data type: ``hipblasLtExperimentalFusionDescriptor_t``.
 */
#define HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE ((hipblasLtMatmulDescAttributes_t)(HIPBLASLT_EXPERIMENTAL_ENUM_BIT | 3))

/*! \ingroup experimental_module
 *  \brief Matmul descriptor attribute: attach a fused prologue to this matmul.
 *
 *  \details
 *  The value is a ``hipblasLtExperimentalFusionDescriptor_t`` whose stages were added with
 *  ``hipblasLtExperimentalFusionAddPrologue``. It is referenced, not copied, and validated, as
 *  for ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE``. A matmul runs at most one
 *  all-to-all, so ``hipblasLtMatmulAlgoGetHeuristic`` and ``hipblasLtMatmul`` reject a matmul
 *  with all-to-all stages attached through both attributes, and a descriptor attached through
 *  the attribute that does not match its stages. With an all-to-all attached through either
 *  attribute, ``HIPBLASLT_MATMUL_DESC_EPILOGUE`` must stay ``HIPBLASLT_EPILOGUE_DEFAULT`` now.
 *  Set the value to NULL to detach. Data type: ``hipblasLtExperimentalFusionDescriptor_t``.
 */
#define HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE ((hipblasLtMatmulDescAttributes_t)(HIPBLASLT_EXPERIMENTAL_ENUM_BIT | 4))

/*! \ingroup experimental_module
 *  \brief Stages that can be selected on a fused epilogue descriptor.
 *
 *  \details
 *  Unlike the flat ``hipblasLtEpilogue_t`` enum, these values name epilogue stages that are
 *  accumulated into a ``hipblasLtExperimentalFusionDescriptor_t`` via
 *  ``hipblasLtExperimentalFusionAddEpilogue`` and attached to a matmul descriptor through
 *  ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE``.
 *
 *  Every stage belongs to a family with its own composition rule. All-to-all is the collective
 *  family: a single stage that does not compose with any other, so adding a companion stage is
 *  rejected at ``Add`` time.
 *
 *  These values are disjoint from those of ``hipblasLtExperimentalFuseablePrologue_t``.
 */
typedef enum {
  HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX = 5, /**<Collective family: redistribute a leading run of D's free-0 (feature) positions across the ranks of the registered device communicator, from the GEMM's own store path. Single stage; not chainable. The ``PREFIX`` suffix names the dispatch criterion - the exported region is the positional run ``[0, AM)`` given by ``HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT``.*/
} hipblasLtExperimentalFuseableEpilogue_t;

/*! \ingroup experimental_module
 *  \brief Stages that can be selected on a fused prologue.
 *
 *  \details
 *  A prologue stage acts on an operand before the main loop. Its stages are accumulated into a
 *  ``hipblasLtExperimentalFusionDescriptor_t`` via ``hipblasLtExperimentalFusionAddPrologue``
 *  and attached to a matmul descriptor through
 *  ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE``; the descriptor type, its attributes,
 *  and ``hipblasLtExperimentalFusionSetAttribute`` are shared with the fused epilogue. A
 *  descriptor holds the stages of one side only. All-to-all is a single stage that does not
 *  compose with any other.
 *
 *  These values are disjoint from those of ``hipblasLtExperimentalFuseableEpilogue_t``.
 */
typedef enum {
  HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX = 6, /**<Collective: before the main loop, gather a leading run ``[0, AK)`` of B's K positions from the ranks of the registered device communicator, so that rank ``r`` multiplies A by the K run assembled from block ``r`` of every rank's B; see ``HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS`` for the layout. ``AK`` is K in this release. With ``HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_KEEP``, the staging buffer afterwards holds the gathered B as ``N * K`` elements laid out ``[token, k]`` with k contiguous, K positions ``[j * K / world, (j + 1) * K / world)`` being the block rank ``j``'s B holds for this rank. Single stage; not chainable.*/
} hipblasLtExperimentalFuseablePrologue_t;

/*! \ingroup experimental_module
 *  \brief Attributes settable on a fusion descriptor.
 */
typedef enum {
  HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES = 7, /**<Required by a solution using the SDMA transport. Host array of ``world`` ``hipblasLtExperimentalSdmaQueue_t`` entries; entry ``j`` is this device's copy-engine queue targeting rank ``j``, with ``j == rank`` the loopback queue. On gfx942 and gfx950 every other queue must be on an even xGMI SDMA engine in 2..14. On a gfx1250 epilogue the entries of this rank and of the ``HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD`` ranks given to ``hipblasLtExperimentalSetDeviceComm_v2`` are not used and may be all null: this rank's kernel stores their tiles straight into their receive buffers, which must then be writable by this device's kernels. On a prologue the entry ``j == rank`` is not used and may be all null; on gfx1250 so may the entry of any other rank as long as one of them is complete: that rank's copies then go on the queue of the last of the other ranks, counting from ``rank + 1`` modulo ``world``, whose entry is not null. Without this attribute ``hipblasLtMatmulAlgoGetHeuristic`` returns no algorithm. The library copies the entries and never interprets the addresses, so the caller's array need not outlive the call - but the queues themselves must outlive the launch group. Data type: ``const hipblasLtExperimentalSdmaQueue_t*``.*/
  HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS = 8, /**<Required on an epilogue; not used on a prologue. Host array of ``world`` pointers in rank order; entry ``j`` is the address, in this process, of rank ``j``'s receive buffer. The buffer holds ``world * N * (AM / world)`` elements of D's type, laid out ``[source, token, feature]`` with feature contiguous and the unpadded ``N`` as the source stride. Data type: ``void* const*``.*/
  HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT = 9, /**<Required on an epilogue; optional on a prologue. ``AM``, the number of leading free-0 (feature) positions of D that are redistributed; the per-rank shard is ``AM / world``. Must be positive and divide by ``world``. This participates in solution selection, so it has the same standing as M, N, and K: setting it after ``hipblasLtMatmulAlgoGetHeuristic`` invalidates the returned algo. On a prologue it is ``AK``, the number of leading K positions gathered, defaulting to K; it must equal K in this release. Data type: ``int64_t``.*/
  HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE = 10, /**<Optional. How receive completion is established. ``HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL`` is the default; ``HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED`` is accepted on an epilogue only, and a prologue that carries it is rejected with ``HIPBLAS_STATUS_INVALID_VALUE`` by ``hipblasLtMatmulAlgoGetHeuristic``, ``hipblaslt_ext::matmulIsAlgoSupported`` and ``hipblasLtMatmul``. Data type: ``hipblasLtExperimentalA2ACompletionMode_t``.*/
  HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL = 11, /**<Optional, default ``0``. Which of the communicator's ``nChannels`` flag channels this operation uses. Concurrent operations need distinct channels; those on different streams also need disjoint queue sets, and separate handles since a ``hipblasLtHandle_t`` is not safe for concurrent use across multiple HIP streams. Reuse requires every rank's previous operation on the channel to have retired, which a stream sync does not establish; a deferred operation retires when its ``hipblasLtExperimentalDeviceCommWait`` has completed on the device. Recv buffers carry the same requirement. Epilogue and prologue operations share the channels, so the reuse rule applies across both. A channel carries at most one deferred operation in flight: from the matmul that carries ``HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED`` until its ``hipblasLtExperimentalDeviceCommWait``, a ``hipblasLtMatmul`` on the same handle that uses the channel returns ``HIPBLAS_STATUS_INVALID_VALUE`` and launches nothing. Every rank of one launch group must pass the same channel, which the library cannot verify. Data type: ``uint32_t``.*/
  HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS = 12, /**<Required on a prologue. Host array of ``world`` pointers in rank order; entry ``j`` is the address, in this process, of rank ``j``'s B. The entry ``j == rank`` is not used and may be null; this rank's B is the one passed to ``hipblasLtMatmul``, and it must be the allocation every peer holds as its entry ``rank``, which the library does not check. Each rank's B holds ``world * N * (K / world)`` elements of B's type laid out ``[destination, token, k]`` with k contiguous; block ``d`` is the part rank ``d`` consumes. The B layout passed to the matmul is nominal (``K x N``, column-major, ``ldb == K``) and does not describe this memory. This is the layout of an epilogue's receive buffer with ``AM == K``, so B can be allocated and IPC-mapped the same way. Every rank's B must be written and visible to its peers before any rank launches, which the library does not establish: for example, each rank synchronizes the stream that writes its B and then joins a host barrier. Once this rank's stream is synchronized after the call, its B may be overwritten. Data type: ``void* const*``.*/
  HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_BUFFER = 18, /**<Required on a prologue. Device buffer of at least ``N * K`` elements of B's type that receives the blocks gathered from the other ranks. Its base must be 128-byte aligned and it must not overlap A, B, C, or D. Its contents after the call are undefined unless ``HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_KEEP`` is set. Data type: ``void*``.*/
  HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_KEEP = 19, /**<Prologue only; optional, default ``0``. Nonzero: the call also writes this rank's own part of the gathered operand into ``HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_BUFFER``, so that afterwards the buffer holds the whole gathered operand, laid out as the prologue stage describes. Work ordered after the call on this rank's stream may read the staging buffer, until the next call that uses it. Requires ``world >= 2``. Data type: ``uint32_t``.*/
} hipblasLtExperimentalFusionAttribute_t;

/*! \ingroup experimental_module
 *  \brief How a fused all-to-all establishes receive completion.
 */
typedef enum {
  HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL = 14, /**<The kernel does not retire until this rank's receive buffer is fully populated and this rank's engines have finished reading \p D, so ordinary stream semantics cover the collective: once this rank's stream is synchronized the receive buffer is safe to read and \p D is safe to overwrite. On a prologue, the kernel does not retire until every peer's engines have finished reading this rank's \p B, so once this rank's stream is synchronized \p B is safe to overwrite; every rank of the launch group must launch the call.*/
  HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED = 20, /**<The kernel may retire before this rank's receive buffer is fully populated and before this rank's engines have finished reading \p D. ``hipblasLtExperimentalDeviceCommWait`` establishes both, with the guarantees of ``HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL``. Accepted on an epilogue only. See ``hipblasLtExperimentalDeviceCommWait`` for the caller obligations.*/
} hipblasLtExperimentalA2ACompletionMode_t;

/*! \ingroup experimental_module
 *  \brief One caller-created copy-engine (SDMA) queue, as four addresses.
 *
 *  \details
 *  Creating a copy-engine queue means allocating its ring and creating the queue against a
 *  topology node and engine, all of which goes through the kernel-mode thunk. Leaving that to
 *  the caller is what keeps the thunk out of hipBLASLt's build: the caller reads these four
 *  values out of the queue it created, and the library stores them and hands them to the kernel
 *  without interpreting any of them.
 */
typedef struct {
  void* queueBuf; /**<Copy-engine ring base.*/
  void* rptr;     /**<Hardware read pointer.*/
  void* wptr;     /**<Hardware write pointer.*/
  void* doorbell; /**<Doorbell.*/
} hipblasLtExperimentalSdmaQueue_t;

/*! \ingroup experimental_module
 *  \brief Where a rank's device sits relative to this rank's; see the \p peerRelation argument of
 *  ``hipblasLtExperimentalSetDeviceComm_v2``.
 */
typedef enum {
  HIPBLASLT_EXPERIMENTAL_PEER_SELF      = 15, /**<This rank.*/
  HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD = 16, /**<Another partition of this rank's card.*/
  HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE = 17, /**<A device on another card of this node.*/
} hipblasLtExperimentalPeerRelation_t;

/*! \ingroup experimental_module
 *  \brief Opaque handle representing a fused epilogue or prologue.
 *
 *  \details
 *  Use the following functions to manipulate this handle:
 *
 *  \ref hipblasLtExperimentalFusionCreate(): To create one instance of the handle.
 *
 *  \ref hipblasLtExperimentalFusionAddEpilogue(): To select a fused epilogue stage.
 *
 *  \ref hipblasLtExperimentalFusionAddPrologue(): To select a fused prologue stage.
 *
 *  \ref hipblasLtExperimentalFusionSetAttribute(): To configure that stage's parameters.
 *
 *  \ref hipblasLtExperimentalFusionDestroy(): To destroy a previously created handle and release
 *  the resources.
 *
 *  The side the descriptor is attached to, ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE``
 *  or ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE``, must match the side its stages were
 *  added to.
 *
 *  Every rank of one launch group passes the same matmul problem, algo, and descriptor
 *  attributes; only the per-rank array entries differ. The library cannot verify this.
 */
typedef struct hipblasLtExperimentalFusionDescriptor* hipblasLtExperimentalFusionDescriptor_t;

/*! \ingroup experimental_module
 *  \brief Largest world size a device communicator supports.
 *
 *  \details
 *  An implementation limit rather than an API one: the kernel's per-peer state is a fixed-size
 *  array and the drain wait's lane mask also bounds it.
 */
#define HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD 8

/*! \ingroup experimental_module
 *  \brief Alignment, in bytes, every flag region passed to
 *  ``hipblasLtExperimentalSetDeviceComm_v2`` must have.
 */
#define HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT 64

/*! \ingroup experimental_module
 *  \brief Size of the flag region one rank of a device communicator needs.
 *
 *  \details
 *  Each rank owns one flag region of this size, which the caller allocates and every peer then
 *  addresses; see ``hipblasLtExperimentalSetDeviceComm_v2``. The size is a property of the kernels
 *  the library was built with, so query it rather than hard-coding it.
 *
 *  @param[in]
 *  nChannels   number of independent channels the region holds; at least ``1``.
 *  @param[out]
 *  bytes       receives the region's size in bytes.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       \p bytes holds the size.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p nChannels is zero or \p bytes is NULL.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtExperimentalDeviceCommFlagBytes(uint32_t nChannels, size_t* bytes);

/*! \ingroup experimental_module
 *  \brief Register this handle's view of a device communicator.
 *
 *  \details
 *  A collective fused epilogue or prologue needs to know which rank it is, how many peers it has,
 *  and where each peer's flag region lives. This call records all three. The caller allocates
 *  the flag regions and makes them addressable across the group, with whatever transport it
 *  already uses for the receive buffers or peer B: RCCL symmetric windows
 *  (``ncclGetPeerDevicePointer``), rocSHMEM (``rocshmem_ptr``), or HIP IPC. The library performs
 *  no rendezvous, allocation or mapping of its own, and the same entry point serves ranks that
 *  are threads of one process and ranks that are separate processes.
 *
 *  Each rank owns one region of ``hipblasLtExperimentalDeviceCommFlagBytes(nChannels)`` bytes,
 *  holding \p nChannels independent channels. A region must
 *
 *  - be resident on its owner's device, and allocated fine-grained or uncached
 *    (``hipDeviceMallocFinegrained``, ``hipDeviceMallocUncached``, or a VMM allocation of type
 *    ``hipMemAllocationTypeUncached``): peers write it (copy engines or kernel stores) while
 *    the owner's kernel polls it;
 *  - be aligned to ``HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT`` bytes;
 *  - be zero-filled, and every write to it complete, before the first collective that uses it;
 *  - not be written by the caller while a collective that uses it is in flight on any rank.
 *    The kernel sets each flag back to zero when a collective completes, or, for a deferred
 *    collective, when the matching ``hipblasLtExperimentalDeviceCommWait`` completes, so another
 *    handle can register the same region later. If a collective does not complete, stop all ranks
 *    and zero-fill the region again before a handle registers it; and
 *  - outlive every handle that registered it, and every collective launched on those handles.
 *
 *  Every rank must register with the same \p world and \p nChannels, and \p peerFlags must
 *  name the same regions on every rank, each as addressed from that rank's process. The
 *  library checks only that this rank's own entry is device memory on the handle's device; it
 *  cannot verify the rest. A mismatch does not return an error: a peer can write past the end
 *  of a smaller region and corrupt memory on the GPU that owns it.
 *
 *  Registration may be made at most once per handle, which makes \p world immutable: \p world
 *  participates in solution selection, so changing communicators means destroying the handle.
 *  Registration is optional but is not a fallback - a collective stage on a handle with no
 *  communicator fails at ``hipblasLtMatmul`` rather than degrading to an unfused GEMM.
 *
 *  @param[in]
 *  handle      hipBLASLt library context. Must not already carry a communicator.
 *  @param[in]
 *  rank        this rank's index; must be less than \p world.
 *  @param[in]
 *  world       number of ranks in the group; ``1`` to
 *              ``HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD``.
 *  @param[in]
 *  nChannels   number of independent channels in each region, one per concurrent operation.
 *              Must be at least ``1``. See ``HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL``.
 *  @param[in]
 *  peerFlags   host array of \p world pointers in rank order; entry ``j`` is the address, from
 *              this rank's device, of rank ``j``'s flag region, and entry \p rank is this rank's
 *              own. Peer entries must already be accessible from this rank's device, through
 *              peer access, an IPC mapping, or a VMM access descriptor. The library copies the
 *              entries, so the array need not outlive the call.
 *  @param[in]
 *  peerRelation NULL, or a host array of \p world relations in rank order; entry ``j`` is
 *              where rank ``j``'s device sits relative to this rank's. Entry \p rank must be
 *              ``HIPBLASLT_EXPERIMENTAL_PEER_SELF`` and no other entry may be. NULL makes every
 *              other rank ``HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE``. On gfx1250, a fused GemmA2A
 *              epilogue writes this rank and the ``HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD`` ranks
 *              with its own kernel stores instead of a copy engine, so their
 *              ``HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES`` entries are not used. The library
 *              copies the entries, so the array need not outlive the call.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS         the communicator is registered on this handle.
 *  \retval HIPBLAS_STATUS_NOT_INITIALIZED \p handle is null / uninitialized.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE   \p rank is not less than \p world, \p world is outside
 *                                         its range, \p nChannels is zero, \p peerFlags or one of
 *                                         its entries is NULL or misaligned, \p peerRelation has
 *                                         an entry that is not a
 *                                         ``hipblasLtExperimentalPeerRelation_t`` or does not
 *                                         mark exactly entry \p rank as
 *                                         ``HIPBLASLT_EXPERIMENTAL_PEER_SELF``, or this handle
 *                                         already carries a communicator.
 */
HIPBLASLT_EXPORT
hipblasStatus_t
    hipblasLtExperimentalSetDeviceComm_v2(hipblasLtHandle_t                          handle,
                                          uint32_t                                   rank,
                                          uint32_t                                   world,
                                          uint32_t                                   nChannels,
                                          void* const*                               peerFlags,
                                          const hipblasLtExperimentalPeerRelation_t* peerRelation);

/*! \ingroup experimental_module
 *  \brief Wait, in stream order, for a deferred collective on a channel to complete.
 *
 *  \details
 *  Completes a ``hipblasLtMatmul`` that carried
 *  ``HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED`` on channel \p channel of \p handle. The
 *  call returns to the host at once; the wait itself runs on \p stream. Work ordered after it on
 *  \p stream sees this rank's receive buffer fully populated, and may overwrite \p D, as it
 *  would after the same matmul with ``HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL``.
 *
 *  \p handle and \p channel identify the matmul: a channel carries at most one deferred
 *  collective at a time. Call this exactly once per deferred matmul, on the stream that matmul was
 *  launched on. A second call for the same matmul returns an error, and so does a
 *  ``hipblasLtMatmul`` on the channel before this call. The library can only check this within
 *  \p handle and cannot detect a missing wait; without it, a later collective that uses the
 *  channel's flags through another handle can hang.
 *
 *  The caller must, for every deferred matmul, (1) enqueue this wait exactly once, with the same
 *  handle and channel, so that it runs after the matmul on the matmul's stream, and capture both
 *  or neither; (2) before that wait, in stream order, not read this rank's receive buffer and not
 *  write \p D; start another collective, epilogue or prologue, on the channel only after every
 *  rank's wait has completed on the device, for example once each rank has synchronized its stream
 *  and the ranks have met at a host barrier; keep the buffers involved allocated and IPC-mapped
 *  until the wait has completed on the device; (3) issue the matmul on every rank of the launch
 *  group, in the same order and on the same channel.
 *  Deferred operations on different channels may be in flight together and be waited on in any
 *  order; on one stream they may also use the same SDMA queues.
 *
 *  @param[in]
 *  handle      hipBLASLt library context that carries a communicator.
 *  @param[in]
 *  channel     the channel of the deferred matmul; less than the communicator's ``nChannels``.
 *  @param[in]
 *  stream      the stream the deferred matmul was launched on.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS         the wait is enqueued on \p stream.
 *  \retval HIPBLAS_STATUS_NOT_INITIALIZED \p handle is null.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE   \p handle carries no communicator, \p channel is not
 *                                         less than ``nChannels``, no deferred matmul is pending
 *                                         on \p channel, or \p stream is not the stream of that
 *                                         matmul.
 *  \retval HIPBLAS_STATUS_INTERNAL_ERROR  the wait could not be launched.
 *
 *  On any other status than HIPBLAS_STATUS_SUCCESS, a pending deferred matmul stays pending and
 *  its channel stays unusable; call this again once the cause is fixed. If the capture that holds
 *  the matmul was invalidated, capture this call into a new graph on the same stream and destroy
 *  that graph without launching it; this frees the channel.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtExperimentalDeviceCommWait(hipblasLtHandle_t handle,
                                                    uint32_t          channel,
                                                    hipStream_t       stream);

/*! \ingroup experimental_module
 *  \brief Create a fusion descriptor.
 *
 *  \details
 *  Creates an empty fusion descriptor. Select a stage with
 *  ``hipblasLtExperimentalFusionAddEpilogue`` or ``hipblasLtExperimentalFusionAddPrologue``,
 *  configure it with ``hipblasLtExperimentalFusionSetAttribute``, and attach it to a matmul
 *  descriptor through ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE`` or
 *  ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE`` respectively.
 *
 *  @param[out]
 *  desc  receives the created descriptor.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the descriptor was created.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc is null.
 *  \retval HIPBLAS_STATUS_ALLOC_FAILED  the descriptor could not be allocated.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtExperimentalFusionCreate(hipblasLtExperimentalFusionDescriptor_t* desc);

/*! \ingroup experimental_module
 *  \brief Select a fused epilogue stage on a descriptor.
 *
 *  \details
 *  Appends \p epilogue to the descriptor's stages. Every stage belongs to a family, derived from
 *  \p epilogue rather than declared by the caller, and each family defines which of its stages
 *  may be combined and in what order. A stage that does not compose with those already present
 *  is rejected here rather than at launch. See \ref hipblasLtExperimentalFuseableEpilogue_t for
 *  the per-family rules.
 *
 *  @param[in]
 *  desc      the descriptor to add to.
 *  @param[in]
 *  epilogue  the stage to select.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the stage was added.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc is null, \p epilogue is unrecognized, \p epilogue
 *                                       is already present, it does not compose with the
 *                                       stages already on the descriptor, or the descriptor
 *                                       holds prologue stages.
 */
HIPBLASLT_EXPORT
hipblasStatus_t
    hipblasLtExperimentalFusionAddEpilogue(hipblasLtExperimentalFusionDescriptor_t desc,
                                           hipblasLtExperimentalFuseableEpilogue_t epilogue);

/*! \ingroup experimental_module
 *  \brief Select a fused prologue stage on a descriptor.
 *
 *  \details
 *  Appends \p prologue to the descriptor's stages, as ``hipblasLtExperimentalFusionAddEpilogue``
 *  does for an epilogue stage. A descriptor carrying prologue stages is attached through
 *  ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE``. See
 *  \ref hipblasLtExperimentalFuseablePrologue_t for the per-family rules.
 *
 *  @param[in]
 *  desc      the descriptor to add to.
 *  @param[in]
 *  prologue  the stage to select.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the stage was added.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc is null, \p prologue is unrecognized, \p prologue
 *                                       is already present, it does not compose with the stages
 *                                       already on the descriptor, or the descriptor holds
 *                                       epilogue stages.
 */
HIPBLASLT_EXPORT
hipblasStatus_t
    hipblasLtExperimentalFusionAddPrologue(hipblasLtExperimentalFusionDescriptor_t desc,
                                           hipblasLtExperimentalFuseablePrologue_t prologue);

/*! \ingroup experimental_module
 *  \brief Set a parameter of a fused stage.
 *
 *  \details
 *  Stage parameters travel with the stage that consumes them, so they are set here rather than on
 *  the matmul descriptor. Which attributes apply, and which of them are required, follows from
 *  the stages added to \p desc; see \ref hipblasLtExperimentalFusionAttribute_t. An array-valued
 *  attribute takes the address of a host array together with the size of all of its elements,
 *  and the library copies the entries, so the caller's array need not outlive the call.
 *
 *  @param[in]
 *  desc         the descriptor to configure.
 *  @param[in]
 *  attr         which parameter to set.
 *  @param[in]
 *  buf          the value to set. Must not be null.
 *  @param[in]
 *  sizeInBytes  size of \p buf. Must be at least the attribute's element size, and for an
 *               array-valued attribute an exact multiple of it.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS       the value was stored.
 *  \retval HIPBLAS_STATUS_INVALID_VALUE \p desc or \p buf is null, \p attr is unrecognized,
 *                                       \p sizeInBytes does not match the attribute, or the
 *                                       value is outside the attribute's accepted range.
 */
HIPBLASLT_EXPORT
hipblasStatus_t
    hipblasLtExperimentalFusionSetAttribute(hipblasLtExperimentalFusionDescriptor_t desc,
                                            hipblasLtExperimentalFusionAttribute_t  attr,
                                            const void*                             buf,
                                            size_t                                  sizeInBytes);

/*! \ingroup experimental_module
 *  \brief Destroy a fusion descriptor.
 *
 *  \details
 *  Releases the descriptor. Any matmul descriptor still referencing it must not be used
 *  afterwards. Destroying the descriptor does not touch the memory its attributes named, which
 *  stays the caller's to free.
 *
 *  @param[in]
 *  desc  the descriptor to destroy. Passing NULL is not an error.
 *
 *  \retval HIPBLAS_STATUS_SUCCESS the descriptor was destroyed.
 */
HIPBLASLT_EXPORT
hipblasStatus_t hipblasLtExperimentalFusionDestroy(hipblasLtExperimentalFusionDescriptor_t desc);

#ifdef __cplusplus
}
#endif
