/*! \file */
/* ************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#pragma once

#include "hip_owners.hpp"
#include "rocblaslt.h"
#include "rocblaslt_adaptive_sm_controller.hpp"
//#include "rocblaslt_ostream.hpp"
#include <atomic>
#include <fstream>
#include <hip/hip_runtime_api.h>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>

/** Value of HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT that means
 *  "inherit HIPBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK (default 0x3)".
 *  Matches the DEFAULT member of cudaEmulationSpecialValuesSupport. */
constexpr uint32_t HIPBLASLT_EMULATION_SV_SUPPORT_DEFAULT = 0xFFFFu;

/********************************************************************************
 * \brief Internal definition of the opaque hipblasLtEmulationDescriptor type.
 * Attached to a matmul descriptor via HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR.
 * Attaching it does not enable emulation (that is done by the compute type or
 * the HIPBLAS_EMULATE_{DOUBLE,SINGLE}_PRECISION env var); it only tunes settings.
 * Use force_off (internal only) to prevent re-entry from the native-GEMM fallback.
 *******************************************************************************/
struct hipblasLtEmulationDescriptor
{
    rocblaslt_emulation_strategy             emulation_strategy   = rocblaslt_emulation_strategy_default;              /**< DEFAULT = use process-wide env-var default (PERFORMANT unless overridden) */
    uint32_t emulation_sv_support = HIPBLASLT_EMULATION_SV_SUPPORT_DEFAULT; /**< Special-values bitmask (bit 0 = Inf, bit 1 = NaN; 0 = none; 0xFFFF = DEFAULT = inherit HIPBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK, which defaults to 0x3). Same layout as cudaEmulationSpecialValuesSupport. */
    int32_t  emulation_fixedpoint_mantissa_control           = 0;       /**< Stored and returned by Get; not used by the emulation yet */
    int32_t  emulation_fixedpoint_max_mantissa_bits          = 0;       /**< 0 = inherit env var; 1..52 for FP64 (1..23 for FP32) */
    int32_t  emulation_fixedpoint_mantissa_bit_offset        = 0;       /**< Stored and returned by Get; not used by the emulation yet */
    int32_t* emulation_fixedpoint_mantissa_bit_count_pointer = nullptr; /**< Stored as-is and returned by Get; never dereferenced */
    /** Internal use only: set by native_gemm_fallback to prevent recursive re-entry.
     *  Not accessible via any public API. Must not be set from user code. */
    bool force_off = false;
};

struct _rocblaslt_attribute
{
    _rocblaslt_attribute() {};

    ~_rocblaslt_attribute();

    void clear();

    const void* data();

    size_t length();

    size_t get(void* out, size_t size);

    template <typename T>
    size_t get(T* out)
    {
        return get(out, sizeof(T));
    }

    void set(const void* in, size_t size);

    template <typename T>
    void set(const T* in)
    {
        set(in, sizeof(T));
    }

private:
    void*  _data      = nullptr;
    size_t _data_size = 0;
};

namespace TensileLite
{
    struct KernelInvocation;
}

struct PendingCommWait
{
    const void*                                streamKey;
    std::vector<TensileLite::KernelInvocation> kernels;
};

/********************************************************************************
 * \brief rocblaslt_handle is a structure holding the rocblaslt library context.
 * It must be initialized using rocblaslt_create_handle()
 * and the returned handle must be passed
 * to all subsequent library function calls.
 * It should be destroyed at the end using rocblaslt_destroy_handle().
 *******************************************************************************/
// Writes a failed free of a check-numerics buffer where the other
// HIPBLASLT_CHECK_NUMERICS diagnostics go.
void rocblaslt_check_numerics_log_release(const char* what, hipError_t err) noexcept;

#ifdef HIPBLASLT_USE_ROCROLLER
struct rocblaslt_rocroller_deleter
{
    void operator()(void* rocroller_handle) const noexcept;
};
#endif

struct _rocblaslt_handle
{
    // Acquires the members below in declaration order. If a required step
    // fails, it throws a rocblaslt_status and the members built so far free
    // themselves. An optional feature that fails to set up is turned off.
    _rocblaslt_handle();
    // Doesn't call release_all(), which rocblaslt_destroy calls first; the
    // members of a handle deleted without it still free themselves.
    ~_rocblaslt_handle();

    // Releases every resource in reverse order of acquisition and returns the
    // first error, including a failure to make this handle's device current or
    // to make the caller's device current again. Every resource is released
    // whatever the earlier steps returned; one whose free fails is leaked and
    // logged.
    hipError_t release_all() noexcept;
    // release_all()'s check-numerics step: the teardown drain (when `drain`
    // is set, meaning this handle's device is current), the flag and mirror
    // frees, and the tail report.
    hipError_t release_check_numerics(bool drain) noexcept;
    void report_check_numerics_tail(uint32_t first_nan, uint32_t call_id_snapshot, uint32_t every);

    void reset_pending_comm_wait(size_t channels);

    // device id
    int device;
    // device properties
    hipDeviceProp_t properties;
    // device wavefront size
    int wavefront_size;
    // asic revision
    int asic_rev;

    // GSU (MBSK) reduction flags, and the amax reduction counter. Shared across
    // streams, indexed by problem, exactly as before.
    rocblaslt::DeviceBuffer Synchronizer{"Synchronizer"};
    // Stream-K inter-workgroup flags. Private to a (stream, problem) pair; see
    // streamKFlagsForStream below.
    rocblaslt::DeviceBuffer StreamKFlags{"StreamKFlags"};
    // pointer mode ; default mode is host
    rocblaslt_pointer_mode pointer_mode = rocblaslt_pointer_mode_host;

    // Handle-level SM-count-target override. Set via hipblasLtSetSmCountTarget
    // (the analogue of cublasSetSmCountTarget). 0 (default) means "no
    // override; use all CUs the device exposes". Negative values are rejected
    // by the setter. A per-matmul descriptor or preference attribute, when
    // non-zero, takes precedence over this handle-level value.
    int32_t sm_count_target = 0;

    // Handle-level uniform-summation-order request. 0 off, 1 on; see hipblaslt.h.
    int32_t uniform_summation_order = 1;

    // -1: rocRoller (or the checked-in KFA kernels) for block-scaled GEMMs.
    //  1: force that path. 0: Tensile only. Parsed even when rocRoller is not linked.
    int useRocRoller = -1;
#ifdef HIPBLASLT_USE_ROCROLLER
    std::unique_ptr<void, rocblaslt_rocroller_deleter> rocroller_handle;
#endif

    // HIPBLASLT_CHECK_NUMERICS state. Read once in the ctor; opt-in via env.
    // See check_numerics_matrix.hpp for the scanner protocol.
    hipblaslt_check_numerics_mode check_numerics = hipblaslt_check_numerics_mode_no_check;

    // 4-byte device slot; scanner does atomicCAS(0, call_id) so the slot
    // holds the FIRST matmul's call_id whose D contained a NaN. Always a
    // hipMalloc allocation: a device atomic against mapped host memory is a
    // PCIe AtomicOp, and root ports without an AtomicOp completer drop it.
    rocblaslt::DeviceBuffer check_numerics_flag{"check-numerics flag",
                                                rocblaslt_check_numerics_log_release};
    // STOP_ON_FIRST host mirror (empty otherwise). The CAS winner publishes
    // call_id here with a plain store so scan_D can peek without syncing.
    // get() is the CPU address; mapped() is the device address of the same
    // allocation passed into the scanner kernel.
    rocblaslt::PinnedHostBuffer check_numerics_flag_host{"check-numerics host mirror",
                                                         rocblaslt_check_numerics_log_release};
    // Per-matmul counter; 1-indexed so 0 stays the "no NaN" sentinel.
    std::atomic<uint32_t> check_numerics_call_id{0};
    uint32_t              check_numerics_scan_every = 1u;
    uint32_t              check_numerics_scan_from  = 1u;
    uint32_t              check_numerics_scan_until = ~uint32_t(0);
    bool                  check_numerics_stop_on_first = false;
    // Sticky bypass for scan_D once any caller observes a NaN.
    std::atomic<bool>     check_numerics_short_circuit{false};

    // HIPBLASLT_CHECK_SYNCHRONIZER state, read once in the ctor. See
    // check_synchronizer.hpp for the checker protocol.
    bool check_synchronizer = false;

    // Kernels treat these buffers as inter-workgroup flags that they set, spin
    // on, and reset themselves, so a flag region may only be touched by one
    // kernel at a time. Two GEMMs running concurrently on different streams
    // would otherwise clear a flag the other was still spinning on, leaving that
    // workgroup spinning forever with no error reported.
    //
    // There are two consumers and they want opposite things, so they get two
    // buffers rather than one compromise.
    //
    // GSU reduction (MBSK) needs synchronizerSizePerWG * numTiles * batch ints,
    // which runs into the tens of thousands on the shapes it is selected for.
    // Shrinking that would price MBSK candidates out of selection, so this
    // region keeps the size and the per-problem-only layout it has always had
    // and stays shared across streams. Solution selection is therefore
    // unchanged, and so is the cross-stream exposure of this path: no better
    // than today, but no worse.
    static constexpr size_t c_syncGsuSlotElements  = 409600;
    static constexpr size_t c_syncGsuSlotBytes     = c_syncGsuSlotElements * sizeof(int);
    static constexpr size_t c_syncGsuSlots         = 16;
    static constexpr size_t c_syncGsuTotalElements = c_syncGsuSlots * c_syncGsuSlotElements;

    // GSU flag region for `problemIndex`, or null past the last slot. A group
    // this wide must not run a solution that reads these flags;
    // SynchronizerSizeCheck and calculateAutoGSU are what ensure that.
    void* gsuFlagsForProblem(size_t problemIndex) const
    {
        if(Synchronizer.get() == nullptr || problemIndex >= c_syncGsuSlots)
            return nullptr;
        return Synchronizer.get<char>() + problemIndex * c_syncGsuSlotBytes;
    }

    // Stream-K indexes its flags by workgroup id (StreamK.py emits "flag offset
    // based on CTA index"), so a slot holds one int per Stream-K workgroup and
    // no more; skGrid is 224 on gfx950, which has 256 CUs. At that size every
    // stream can afford its own region, which is what closes the deadlock.
    static constexpr size_t c_syncSkSlotElements = 2048;
    static constexpr size_t c_syncSkSlotBytes    = c_syncSkSlotElements * sizeof(int);
    // Problem slots inside one stream's block: grouped GEMM does select Stream-K
    // solutions, so each problem in a group needs its own region.
    static constexpr size_t c_syncSkSlotsPerStream = 16;
    // A single-problem launch has its stream's whole block from slot 0: only
    // grouped launches use the other slots, and a stream runs its launches in
    // turn. The TilesKPartials custom kernels keep their counters there.
    static constexpr size_t c_syncSkStreamBlockElements
        = c_syncSkSlotsPerStream * c_syncSkSlotElements;
    // Distinct streams one handle can serve with kernels that keep flags in the
    // per-stream block (Stream-K, and the K-split custom kernels). A block is
    // claimed on a stream's first such matmul and held until the handle is
    // destroyed, so this bounds distinct streams per handle rather than
    // concurrent ones; a matmul whose kernel does not read the block claims
    // nothing and runs on any number of streams. PyTorch
    // draws streams from a fixed pool that tops out at 32 distinct hipStream_t
    // however many it is asked for, and a 32-way fan-out needs 33 (the streams
    // plus the default one it forks from); 64 is that working set doubled.
    static constexpr size_t c_syncSkStreamSlots = 64;
    // Allocated once at handle creation: allocating device memory mid-run would
    // break hipGraph capture, and a fixed layout keeps the lookup lock-free.
    // This table is 8 MiB, on top of the 25 MiB GSU one.
    static constexpr size_t c_syncSkTotalElements
        = c_syncSkStreamSlots * c_syncSkSlotsPerStream * c_syncSkSlotElements;

    // Hands back the Stream-K flag region reserved for (`stream`,
    // `problemIndex`) in `out`. Blocks are claimed lock-free; the scan is over
    // at most c_syncSkStreamSlots entries and hits on the first comparison once
    // a stream owns its block.
    //
    // Returns rocblaslt_status_internal_error once every block is taken, or for
    // a problem index past the block. Handing back a shared region instead would
    // silently reintroduce the cross-stream deadlock this separation exists to
    // prevent, and the caller would report success while a workgroup spins
    // forever. With `claim` false a stream that owns no block gets the same
    // error and claims nothing.
    rocblaslt_status streamKFlagsForStream(hipStream_t stream,
                                           size_t      problemIndex,
                                           void**      out,
                                           bool        claim = true)
    {
        *out = nullptr;
        if(StreamKFlags.get() == nullptr)
            return rocblaslt_status_success;

        if(problemIndex >= c_syncSkSlotsPerStream)
            return rocblaslt_status_internal_error;

        const int i = streamSlot(stream, claim);
        if(i < 0)
            return rocblaslt_status_internal_error;

        *out = StreamKFlags.get<char>()
               + (i * c_syncSkSlotsPerStream + problemIndex) * c_syncSkSlotBytes;
        return rocblaslt_status_success;
    }

    // Identifies the stream that `stream` names on the calling thread.
    static const void* streamKey(hipStream_t stream)
    {
        // hipStreamPerThread is a sentinel that resolves to a different stream
        // for every host thread, so every thread would present the same key.
        // Key those by thread instead. The legacy null stream is nullptr, which
        // streamSlot also uses to mean "block free", so it would reserve nothing
        // and alias whichever stream claims that block next; hipStreamLegacy
        // names that same stream and shares its key.
        if(stream == hipStreamPerThread)
        {
            static thread_local char perThreadKey;
            return &perThreadKey;
        }
        if(stream == nullptr || stream == hipStreamLegacy)
        {
            static char legacyNullKey;
            return &legacyNullKey;
        }
        return static_cast<const void*>(stream);
    }

    // Index of the per-stream block owned by `stream`, claiming a free one on
    // first use when `claim` is set; -1 once all c_syncSkStreamSlots are taken,
    // or when `claim` is false and `stream` owns none.
    int streamSlot(hipStream_t stream, bool claim = true)
    {
        const void* key = streamKey(stream);
        for(size_t i = 0; i < c_syncSkStreamSlots; ++i)
        {
            const void* owner = m_skSlotOwner[i].load(std::memory_order_acquire);
            // Blocks are claimed in index order and never released, so the
            // first free one ends the owned ones.
            if(owner == nullptr && !claim)
                return -1;
            if(owner == nullptr)
            {
                const void* expected = nullptr;
                // Whoever wins the exchange owns the block; the loser reads back
                // the winner's key and falls through to the comparison below.
                owner = m_skSlotOwner[i].compare_exchange_strong(
                            expected, key, std::memory_order_acq_rel, std::memory_order_acquire)
                            ? key
                            : expected;
            }
            if(owner == key)
                return static_cast<int>(i);
        }

        return -1;
    }

    // Value-initialised so every block starts unowned.
    std::atomic<const void*> m_skSlotOwner[c_syncSkStreamSlots] = {};

    // Adaptive sm_count_target state, per stream slot; null when the mode is
    // off or its setup failed.
    std::unique_ptr<rocblaslt::adaptive_sm::Controller> adaptive_sm;

    // Device communicator, registered once by hipblasLtExperimentalSetDeviceComm_v2. Every rank
    // registers on its own handle; the W handles form one communicator, of which
    // this is the local view. A world of zero is the absent one: registration
    // rejects a world below one and publishes it only once it has succeeded, so
    // nonzero here means every field below is good.
    uint32_t device_comm_rank     = 0;
    uint32_t device_comm_world    = 0;
    uint32_t device_comm_channels = 0;

    // Completion flags: device_comm_channels independent regions per rank.
    // device_comm_peer_flags[j] is rank j's region as addressed from this
    // process. The caller allocated and mapped every entry and keeps them alive;
    // the handle only borrows them.
    void* device_comm_peer_flags[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD] = {};

    // Indexed by channel, sized to device_comm_channels at registration.
    std::vector<std::optional<PendingCommWait>> pending_comm_wait;

    // A GemmA2A epilogue writes rank j with kernel stores, not an SDMA queue.
    bool device_comm_direct[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD] = {};
};

/********************************************************************************
 * \brief rocblaslt_matrix_layout is a structure holding the rocblaslt matrix
 * content. It must be initialized using rocblaslt_matrix_layout_create()
 * and the retured handle must be passed
 * to all subsequent library function calls that involve the matrix.
 * It should be destroyed at the end using rocblaslt_matrix_layout_destroy().
 *******************************************************************************/
struct _rocblaslt_matrix_layout
{
    // constructor
    _rocblaslt_matrix_layout() = default;
    // destructor
    ~_rocblaslt_matrix_layout() = default;

    // num rows
    uint64_t m = 0;
    // num cols
    uint64_t n = 0;
    // leading dimension
    int64_t ld = 0;
    // data type of the matrix
    hipDataType      type;
    int32_t          batch_count  = 1;
    int64_t          batch_stride = 0;
    int64_t          batch_offset = 0;
    hipblasLtOrder_t order        = HIPBLASLT_ORDER_COL;
    // Batch Mode
    hipblasLtBatchMode_t batch_mode = HIPBLASLT_BATCH_MODE_STRIDED;

    // HIPBLASLT_BATCH_MODE_GROUPED only. The arrays are device pointers with group_count
    // elements; a null array means m, n, or ld applies to every group.
    int32_t     group_count         = 0;
    const void* rows_array          = nullptr;
    const void* cols_array          = nullptr;
    const void* ld_array            = nullptr;
    int32_t     rows_cols_int_width = HIPBLASLT_INTEGER_WIDTH_32;
    int32_t     ld_int_width        = HIPBLASLT_INTEGER_WIDTH_32;
};

// Grouped GEMM size hints from the HIPBLASLT_MATMUL_PREF_GROUPED_* attributes. 0 means not set.
struct rocblaslt_grouped_hints
{
    int64_t avg_rows       = 0;
    int64_t avg_cols       = 0;
    int64_t avg_k          = 0;
    int64_t max_rows       = 0;
    int64_t max_cols       = 0;
    int64_t max_total_rows = 0;
    int64_t max_total_cols = 0;
};

/********************************************************************************
 * \brief rocblaslt_matmul_desc holds the description of the matrix
 *multiplication operation. It is initialized and destroyed with
 *rocblaslt_matmul_desc_create() and rocblaslt_matmul_desc_destroy() functions
 *respectively.
 *******************************************************************************/
struct _rocblaslt_matmul_desc
{
    // constructor
    _rocblaslt_matmul_desc() {};
    // destructor
    ~_rocblaslt_matmul_desc() {};

    // operation applied to the matrix A
    hipblasOperation_t op_A = HIPBLAS_OP_N;
    // operation applied to the matrix B
    hipblasOperation_t op_B = HIPBLAS_OP_N;
    // epilogue operation
    rocblaslt_epilogue epilogue = ROCBLASLT_EPILOGUE_DEFAULT;
    // alpha,beta pointer mode
    rocblaslt_pointer_mode pointermode = rocblaslt_pointer_mode_host;
    // bias vector pointer
    void*       bias      = nullptr;
    void*       scaleA    = nullptr;
    void*       scaleB    = nullptr;
    void*       scaleC    = nullptr;
    void*       scaleD    = nullptr;
    void*       scaleE    = nullptr;
    void*       amaxD     = nullptr;
    hipDataType bias_type = HIPBLASLT_DATATYPE_INVALID;
    // E
    void*       e        = nullptr;
    hipDataType aux_type = HIPBLASLT_DATATYPE_INVALID;
    int64_t     lde      = 0;
    int64_t     stride_e = 0;
    //
    rocblaslt_compute_type compute_type;
    rocblaslt_compute_type compute_type_original;
    hipDataType            compute_input_typeA = HIPBLASLT_DATATYPE_INVALID;
    hipDataType            compute_input_typeB = HIPBLASLT_DATATYPE_INVALID;
    hipDataType            scale_type          = HIPBLASLT_DATATYPE_INVALID;

    RocblasltContractionProblem::ScalingFormat scaleAType
        = RocblasltContractionProblem::ScalingFormat::None;
    RocblasltContractionProblem::ScalingFormat scaleBType
        = RocblasltContractionProblem::ScalingFormat::None;

    float act0 = 0.f;
    float act1 = 0.f;

    // User-supplied target compute-unit count for kernel selection /
    // persistent-grid sizing. 0 (default) means "no constraint; use all
    // CUs the device exposes". Negative values are rejected by the setter.
    int32_t sm_count_target = 0;

    // StreamK tile scheduling mode (hybrid SK3/SK4 tile scheduling for SK5).
    // Exposed via the _EXT attribute namespace (no equivalent in the base C API).
    // Tri-state: 0 = OFF (default; static SK3 unless sm_count_target > 0),
    // 1 = ON (force SK4 dynamic), 2 = AUTO (heuristic picks per launch).
    int32_t streamk_tile_scheduling_ext = 0;

    // Uniform summation order. -1 inherits the handle request; 0 disables;1 enables.
    // See hipblaslt.h for the guarantee.
    int32_t uniform_summation_order = -1;

    // HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT (hipblasLtInt4Encoding_t).
    int32_t int4_encoding_a_ext = 0;

    // HIPBLASLT_MATMUL_DESC_FAST_ACCUM: 1 = default accumulation, 0 = precise.
    int8_t fast_accum = 1;

    // Added this new bias_stride parameter to capture the stride in bias vector to get unique bias vector for each batch in strided batch case. 
    // Default value is 0 which means same bias vector will be used across all batches (broadcast).
    int32_t bias_stride = 0;

    // Grouped GEMM only: 0 = one alpha/beta for all groups, 1 = per-group pointer array.
    int64_t alpha_batch_stride = 0;
    int64_t beta_batch_stride  = 0;

    // Grouped GEMM: hipblasLtMatmul gets no preference, so the heuristic records the
    // hints here. grouped_launch caches launch state built from them.
    rocblaslt_grouped_hints grouped_hints;
    bool                    grouped_hints_set = false;
    std::shared_ptr<void>   grouped_launch;

    // Fused epilogue attached via ROCBLASLT_MATMUL_DESC_FUSED_EPILOGUE. Non-owning:
    // the descriptor is the caller's and must outlive every matmul using this desc.
    const struct hipblasLtExperimentalFusionDescriptor* fused_epilogue = nullptr;
    // Attached via ROCBLASLT_MATMUL_DESC_FUSED_PROLOGUE; non-owning, as above.
    const struct hipblasLtExperimentalFusionDescriptor* fused_prologue = nullptr;

    /* FP64/FP32 emulation settings attached via HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR.
     * Non-owning: the caller's hipblasLtEmulationDesc_t must outlive every matmul
     * using this descriptor.  nullptr means "use all env-var / built-in defaults". */
    const struct hipblasLtEmulationDescriptor* emulation_desc = nullptr;

    std::shared_ptr<void> m_data; // Tensile data
    // Only the original problem data is eligible for recycling.
    const void* m_data_acquired = nullptr;
    int         m_data_pool_key = -1;

    void copy(const _rocblaslt_matmul_desc& src)
    {
        this->op_A                        = src.op_A;
        this->op_B                        = src.op_B;
        this->epilogue                    = src.epilogue;
        this->bias                        = src.bias;
        this->scaleA                      = src.scaleA;
        this->scaleB                      = src.scaleB;
        this->scaleC                      = src.scaleC;
        this->scaleD                      = src.scaleD;
        this->scaleE                      = src.scaleE;
        this->scaleAType                  = src.scaleAType;
        this->scaleBType                  = src.scaleBType;
        this->pointermode                 = src.pointermode;
        this->amaxD                       = src.amaxD;
        this->bias_type                   = src.bias_type;
        this->e                           = src.e;
        this->aux_type                    = src.aux_type;
        this->lde                         = src.lde;
        this->stride_e                    = src.stride_e;
        this->compute_type                = src.compute_type;
        this->compute_type_original       = src.compute_type_original;
        this->compute_input_typeA         = src.compute_input_typeA;
        this->compute_input_typeB         = src.compute_input_typeB;
        this->scale_type                  = src.scale_type;
        this->act0                        = src.act0;
        this->act1                        = src.act1;
        this->sm_count_target             = src.sm_count_target;
        this->streamk_tile_scheduling_ext = src.streamk_tile_scheduling_ext;
        this->uniform_summation_order = src.uniform_summation_order;
        this->int4_encoding_a_ext     = src.int4_encoding_a_ext;
        this->fast_accum              = src.fast_accum;
        this->bias_stride             = src.bias_stride;
        this->alpha_batch_stride      = src.alpha_batch_stride;
        this->beta_batch_stride       = src.beta_batch_stride;
        this->grouped_hints           = src.grouped_hints;
        this->grouped_hints_set       = src.grouped_hints_set;
        this->grouped_launch.reset();
        this->fused_epilogue          = src.fused_epilogue;
        this->fused_prologue          = src.fused_prologue;
        this->emulation_desc              = src.emulation_desc;
    }
};

// Returns false unless desc requests a fused all-to-all.
inline bool rocblaslt_resolve_fused_a2a(const _rocblaslt_matmul_desc& desc,
                                        RocblasltFusionInfo&          out)
{
    return rocblaslt_resolve_fusion(desc.fused_epilogue, desc.fused_prologue, out)
           && out.mode != RocblasltFusionInfo::Mode::Disabled;
}

/********************************************************************************
 * \brief rocblaslt_matmul_preference holds the description of the matrix
 * multiplication preference.
 * It is initialized and destroyed with rocblaslt_matmul_preference_create()
 * and rocblaslt_matmul_preference_destroy() functions respectively.
 *******************************************************************************/
struct _rocblaslt_matmul_preference
{
    // constructor
    _rocblaslt_matmul_preference() {};
    // destructor
    ~_rocblaslt_matmul_preference() {};
    //
    uint32_t search_mode         = 0;
    uint64_t max_workspace_bytes = 0;

    // User-supplied target compute-unit count used as a heuristic-selection
    // hint. 0 (default) means "no constraint; use all CUs the device exposes".
    // Negative values are rejected by the setter.
    int32_t sm_count_target = 0;

    rocblaslt_grouped_hints grouped;

    int64_t alg_config_id     = 0;
    int64_t alg_max_id        = 0;
    int64_t search_iterations = 0;
};

// Resolve the effective sm_count_target hint for a matmul launch using
// the documented precedence (per-matmul preference > per-matmul desc >
// handle). Returns 0 when nothing has been set, meaning "use all CUs
// the device exposes".
inline int32_t effective_sm_count_target(const _rocblaslt_handle*            handle,
                                         const _rocblaslt_matmul_desc*       desc,
                                         const _rocblaslt_matmul_preference* pref)
{
    if(pref && pref->sm_count_target > 0)
        return pref->sm_count_target;
    if(desc && desc->sm_count_target > 0)
        return desc->sm_count_target;
    if(handle)
        return handle->sm_count_target;
    return 0;
}

// True when the hint for a matmul comes from the adaptive estimator: adaptive
// mode on, StreamK tile scheduling AUTO or ON, and no desc or handle hint.
inline bool adaptive_sm_count_applies(const _rocblaslt_handle*      handle,
                                      const _rocblaslt_matmul_desc* desc)
{
    return handle && desc
           && rocblaslt::adaptive_sm::applies(
               handle->adaptive_sm != nullptr,
               desc->streamk_tile_scheduling_ext == HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO
                   || desc->streamk_tile_scheduling_ext == HIPBLASLT_STREAMK_TILE_SCHEDULING_ON,
               desc->sm_count_target,
               handle->sm_count_target);
}

// The uniform summation order that a matmul launch asks for: the first value
// that is not -1 of the C++ preference, the descriptor and the handle. -1 means
// inherit; 0 or 1 replaces the value of the next level, so 0 turns the order off
// for this GEMM also when the handle is on.
inline int32_t effective_uniform_summation_order(const _rocblaslt_handle*      handle,
                                                 const _rocblaslt_matmul_desc* desc,
                                                 int32_t                       pref_uso = -1)
{
    if(pref_uso != -1)
        return pref_uso;
    if(desc && desc->uniform_summation_order != -1)
        return desc->uniform_summation_order;
    if(handle)
        return handle->uniform_summation_order;
    return 1;
}
