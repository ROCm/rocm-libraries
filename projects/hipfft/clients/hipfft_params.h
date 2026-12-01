// Copyright (C) 2021 - 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef HIPFFT_PARAMS_H
#define HIPFFT_PARAMS_H

#include <atomic>
#include <map>
#include <numeric>
#include <optional>
#include <random>

#include "hipfft/hipfft.h"
#include "hipfft/hipfftXt.h"
#ifdef HIPFFT_MPI_ENABLE
#include "hipfft/hipfftMp.h"
#include <mpi.h>
#endif

#include "../shared/client_except.h"
#include "../shared/concurrency.h"
#include "../shared/fft_params.h"
#include "../shared/hipfft_object_wrapper.h"

inline fft_status fft_status_from_hipfftparams(const hipfftResult_t val)
{
    switch(val)
    {
    case HIPFFT_SUCCESS:
        return fft_status_success;
    case HIPFFT_INVALID_PLAN:
    case HIPFFT_ALLOC_FAILED:
        return fft_status_failure;
    case HIPFFT_INVALID_TYPE:
    case HIPFFT_INVALID_VALUE:
    case HIPFFT_INVALID_SIZE:
    case HIPFFT_INCOMPLETE_PARAMETER_LIST:
    case HIPFFT_INVALID_DEVICE:
    case HIPFFT_NOT_IMPLEMENTED:
    case HIPFFT_NOT_SUPPORTED:
        return fft_status_invalid_arg_value;
    case HIPFFT_INTERNAL_ERROR:
    case HIPFFT_EXEC_FAILED:
    case HIPFFT_SETUP_FAILED:
    case HIPFFT_UNALIGNED_DATA:
    case HIPFFT_PARSE_ERROR:
        return fft_status_failure;
    case HIPFFT_NO_WORKSPACE:
        return fft_status_invalid_work_buffer;
    default:
        return fft_status_failure;
    }
}

inline std::string hipfftResult_string(const hipfftResult_t val)
{
    switch(val)
    {
    case HIPFFT_SUCCESS:
        return "HIPFFT_SUCCESS (0)";
    case HIPFFT_INVALID_PLAN:
        return "HIPFFT_INVALID_PLAN (1)";
    case HIPFFT_ALLOC_FAILED:
        return "HIPFFT_ALLOC_FAILED (2)";
    case HIPFFT_INVALID_TYPE:
        return "HIPFFT_INVALID_TYPE (3)";
    case HIPFFT_INVALID_VALUE:
        return "HIPFFT_INVALID_VALUE (4)";
    case HIPFFT_INTERNAL_ERROR:
        return "HIPFFT_INTERNAL_ERROR (5)";
    case HIPFFT_EXEC_FAILED:
        return "HIPFFT_EXEC_FAILED (6)";
    case HIPFFT_SETUP_FAILED:
        return "HIPFFT_SETUP_FAILED (7)";
    case HIPFFT_INVALID_SIZE:
        return "HIPFFT_INVALID_SIZE (8)";
    case HIPFFT_UNALIGNED_DATA:
        return "HIPFFT_UNALIGNED_DATA (9)";
    case HIPFFT_INCOMPLETE_PARAMETER_LIST:
        return "HIPFFT_INCOMPLETE_PARAMETER_LIST (10)";
    case HIPFFT_INVALID_DEVICE:
        return "HIPFFT_INVALID_DEVICE (11)";
    case HIPFFT_PARSE_ERROR:
        return "HIPFFT_PARSE_ERROR (12)";
    case HIPFFT_NO_WORKSPACE:
        return "HIPFFT_NO_WORKSPACE (13)";
    case HIPFFT_NOT_IMPLEMENTED:
        return "HIPFFT_NOT_IMPLEMENTED (14)";
    case HIPFFT_NOT_SUPPORTED:
        return "HIPFFT_NOT_SUPPORTED (16)";
    default:
        return "invalid hipfftResult";
    }
}

class hipfft_params : public fft_params
{
public:
    hipfftHandle plan = INVALID_HIPFFT_PLAN_HANDLE;
    // keep track of token to check when attempting to create new plan
    std::string current_token;

    // hipFFT has two ways to specify transform type - the hipfftType
    // enum, and separate hipDataType enums for input/output.
    // hipfftType has no way to express an fp16 transform, so
    // hipfft_transform_type will not be set in that case.
    std::optional<hipfftType> hipfft_transform_type;
    hipDataType               inputType  = HIP_C_32F;
    hipDataType               outputType = HIP_C_32F;

    int direction;

    std::vector<int>           int_length;
    std::vector<long long int> ll_length;

    hipfftLibXtDesc_wrapper_t xt_input;
    hipfftLibXtDesc_wrapper_t xt_output;

    // backend library can write N worksize values for N GPUs, so
    // allocate a vector for that if necessary
    std::vector<size_t> auto_allocated_worksizes;
    // if auto_allocate == fft_auto_allocation_off, the hipFFT plan(s)
    // will be provided with externally-managed work area(s):
    static std::vector<gpubuf> externally_managed_workareas;

    // JIT callback data pointers, stored in a params-level vector so
    // that they live as long as the plan
    std::vector<void*> load_jit_cb_data_ptrs;
    std::vector<void*> store_jit_cb_data_ptrs;

    static std::vector<size_t> externally_managed_extra_vram_footprint()
    {
        std::vector<size_t> footprint;
        for(const auto& buf : externally_managed_workareas)
            footprint.push_back(buf.size());
        return footprint;
    }

    bool is_preventing_auto_allocation_at_generation() const
    {
        if(vram_footprint_workspace_probe_mode)
            return true;

        if(auto_allocate != fft_auto_allocation_off)
            return false;
        // Let hipFFT sometimes auto-allocate nonetheless so that tests cover its
        // ability to free resources (allocated at generation) when/if some
        // externally-managed workarea(s) are provided after plan generation
        // Note: this member function must return the same result even if called
        // more than once by a given instance, it must be stable for any instance
        return std::hash<std::string>()(token()) % 2 == 1;
    }

    hipfft_params() = default;

    hipfft_params(const fft_params& p)
        : fft_params(p)
    {
    }

    // Copy constructor: copies all configuration but not plan handles or multi-GPU state
    hipfft_params(const hipfft_params& p)
        : fft_params(static_cast<const fft_params&>(p))
        , plan(INVALID_HIPFFT_PLAN_HANDLE)
        , current_token() // no valid current_token yet (in copy) since plan is not copied
        , hipfft_transform_type(p.hipfft_transform_type)
        , inputType(p.inputType)
        , outputType(p.outputType)
        , direction(p.direction)
        , int_length(p.int_length)
        , ll_length(p.ll_length)
        , auto_allocated_worksizes(p.auto_allocated_worksizes)
        , vram_footprint_workspace_probe_mode(p.vram_footprint_workspace_probe_mode)
    {
        // xt_input and xt_output remain nullptr (default-initialized)
    }

    hipfft_params(hipfft_params&& p) = default;
    hipfft_params& operator=(hipfft_params&& other) = default;

    ~hipfft_params()
    {
        free();
    };

    void free()
    {
        if(plan != INVALID_HIPFFT_PLAN_HANDLE)
        {
            hipfftDestroy(plan);
            plan = INVALID_HIPFFT_PLAN_HANDLE;
        }
        xt_input.free();
        xt_output.free();
    }

    // reports the *minimal* VRAM footprints required by hipFFT to execute the
    // transform with this object's configuration.
    // Externally-allocated buffers are ignored herein as they can always be (and
    // are) cleared at plan creation if found excessively large.
    std::vector<size_t> vram_footprint() override
    {
        // No device allocation should be attempted in this function: if one occurs and
        // results in a failure herein, an std::logic_error needs to be thrown so that
        // it's clear that this implementation needs revisions.
        const std::string logic_error_msg_prefix{
            "A failing device allocation caused hipfft_params::vram_footprint() to fail. "
            "Intercepted exception's details:\n"};
        try
        {
            auto footprint = fft_params::io_vram_footprint();
            // Create a temporary copy of this object to measure workspace without
            // modifying the original object's plan state.
            hipfft_params temp_copy(*this);
            // Force plan generation to avoid internal workspace allocation.
            // Set the flag on the temporary copy only.
            temp_copy.vram_footprint_workspace_probe_mode = true;

            const auto plan_status = temp_copy.create_plan();
            if(plan_status != fft_status_success)
            {
                throw std::runtime_error("Plan creation or struct setup failed (temp_copy for "
                                         "vram-probing purposes, error code: "
                                         + std::to_string(plan_status) + ")");
            }
            std::vector<size_t> required_worksizes(temp_copy.get_num_used_gpus(),
                                                   absurd_init_worksize_estimate);
            auto get_size_ret = hipfftGetSize(temp_copy.plan, required_worksizes.data());
            if(get_size_ret != HIPFFT_SUCCESS)
            {
                throw std::runtime_error(
                    "hipfftGetSize failed to query required workspace (return code: "
                    + hipfftResult_string(get_size_ret) + ")");
            }
            if(std::any_of(required_worksizes.begin(), required_worksizes.end(), [](size_t s) {
                   return s == absurd_init_worksize_estimate;
               }))
            {
                throw std::runtime_error(
                    "hipfftGetSize failed to query required workspace (absurd estimate value "
                    "detected in output)");
            }
            const auto workarea_devices = temp_copy.local_devices();
            for(size_t i = 0; i < required_worksizes.size(); ++i)
                footprint.at(workarea_devices.at(i)) += required_worksizes[i];
            return footprint;
        }
        catch(fft_params::work_buffer_alloc_failure& e)
        {
            throw std::logic_error(logic_error_msg_prefix + e.what());
        }
        catch(const DEVICEBUF_MEM_USAGE& e)
        {
            throw std::logic_error(logic_error_msg_prefix + e.what());
        }
    }

    fft_status setup_structs()
    {
        // set direction
        switch(transform_type)
        {
        case fft_transform_type_complex_forward:
        case fft_transform_type_real_forward:
            direction = HIPFFT_FORWARD;
            break;
        case fft_transform_type_complex_inverse:
        case fft_transform_type_real_inverse:
            direction = HIPFFT_BACKWARD;
            break;
        }

        // set i/o types and transform type
        switch(transform_type)
        {
        case fft_transform_type_complex_forward:
        case fft_transform_type_complex_inverse:
        {
            switch(precision)
            {
            case fft_precision_half:
                inputType  = HIP_C_16F;
                outputType = HIP_C_16F;
                hipfft_transform_type.reset();
                break;
            case fft_precision_single:
                inputType             = HIP_C_32F;
                outputType            = HIP_C_32F;
                hipfft_transform_type = HIPFFT_C2C;
                break;
            case fft_precision_double:
                inputType             = HIP_C_64F;
                outputType            = HIP_C_64F;
                hipfft_transform_type = HIPFFT_Z2Z;
                break;
            }
            break;
        }
        case fft_transform_type_real_forward:
        {
            switch(precision)
            {
            case fft_precision_half:
                inputType  = HIP_R_16F;
                outputType = HIP_C_16F;
                hipfft_transform_type.reset();
                break;
            case fft_precision_single:
                inputType             = HIP_R_32F;
                outputType            = HIP_C_32F;
                hipfft_transform_type = HIPFFT_R2C;
                break;
            case fft_precision_double:
                inputType             = HIP_R_64F;
                outputType            = HIP_C_64F;
                hipfft_transform_type = HIPFFT_D2Z;
                break;
            }
            break;
        }
        case fft_transform_type_real_inverse:
        {
            switch(precision)
            {
            case fft_precision_half:
                inputType  = HIP_C_16F;
                outputType = HIP_R_16F;
                hipfft_transform_type.reset();
                break;
            case fft_precision_single:
                inputType             = HIP_C_32F;
                outputType            = HIP_R_32F;
                hipfft_transform_type = HIPFFT_C2R;
                break;
            case fft_precision_double:
                inputType             = HIP_C_64F;
                outputType            = HIP_R_64F;
                hipfft_transform_type = HIPFFT_Z2D;
                break;
            }
            break;
        }
        default:
            throw std::runtime_error("Invalid transform type");
        }

        int_length.assign(length.begin(), length.end());
        ll_length.assign(length.begin(), length.end());

        try
        {
            (void)get_advanced_layout_args<int>();
            (void)get_advanced_layout_args<long long int>();
        }
        catch(const ionembed_exception& e)
        {
            // hipFFT can't do strides that aren't {i,o}nembed-compatible
            return fft_status_invalid_strides;
        }
        catch(...)
        {
            return fft_status_failure;
        }

        // reset auto_allocated_worksizes
        auto_allocated_worksizes.resize(get_num_used_gpus());
        std::for_each(auto_allocated_worksizes.begin(),
                      auto_allocated_worksizes.end(),
                      [](decltype(auto_allocated_worksizes)::value_type& val) { val = 0; });

        hipfftResult ret = HIPFFT_SUCCESS;
        return fft_status_from_hipfftparams(ret);
    }

    fft_status create_plan() override
    {
        // check if we need to make a new plan
        if(current_token == token())
        {
            return fft_status_success;
        }
        else
        {
            if(plan != INVALID_HIPFFT_PLAN_HANDLE)
            {
                hipfftDestroy(plan);
                plan = INVALID_HIPFFT_PLAN_HANDLE;
            }
        }

        auto fft_ret = setup_structs();
        if(fft_ret != fft_status_success)
        {
            return fft_ret;
        }

        hipfftResult ret{HIPFFT_INTERNAL_ERROR};
        switch(get_create_type())
        {
        case PLAN_Nd:
        {
            ret = create_plan_Nd();
            break;
        }
        case PLAN_MANY:
        {
            ret = create_plan_many();
            break;
        }
        case CREATE_MAKE_PLAN_Nd:
        {
            ret = create_make_plan_Nd();
            break;
        }
        case CREATE_MAKE_PLAN_MANY:
        {
            ret = create_make_plan_many();
            break;
        }
        case CREATE_MAKE_PLAN_MANY64:
        {
            ret = create_make_plan_many64();
            break;
        }
        case CREATE_XT_MAKE_PLAN_MANY:
        {
            ret = create_xt_make_plan_many();
            break;
        }
        default:
        {
            throw std::runtime_error("no valid plan creation type");
        }
        }

        if(ret == HIPFFT_SUCCESS && auto_allocate == fft_auto_allocation_off
           && !vram_footprint_workspace_probe_mode)
        {
            ret = set_externally_managed_work_areas();
        }

        // hipFFT can fail plan creation due to allocation failure -
        // tests are expecting a specific exception in that case,
        // because the test was unable to run.  Doesn't mean the test
        // case failed.
        if(ret == HIPFFT_ALLOC_FAILED)
        {
            bool has_external_footprint
                = std::any_of(externally_managed_workareas.begin(),
                              externally_managed_workareas.end(),
                              [](const gpubuf& buf) { return buf.size() > 0; });
            if(!final_attempt_at_plan_creation && has_external_footprint)
            {
                final_attempt_at_plan_creation = true;
                // device allocation(s) in externally_managed_workareas might be
                // larger than needed or even unnecessary for the instance of interest.
                // Free them up and try again before concluding.
                externally_managed_workareas.clear();
                return create_plan();
            }
            else
            {
                throw fft_params::work_buffer_alloc_failure(
                    "plan create failed due to allocation failure",
                    sum(externally_managed_extra_vram_footprint()) + sum(auto_allocated_worksizes));
            }
        }

        // store token to check if plan was already made
        current_token = token();
        return fft_status_from_hipfftparams(ret);
    }

    hipfftResult_t set_stream(hipStream_t stream)
    {
        if(plan == INVALID_HIPFFT_PLAN_HANDLE)
            throw std::runtime_error("Plan must be created before setting a desired stream");
        return hipfftSetStream(plan, stream);
    }

    // cheap check for single-process multi-device parameters (params must be validated)
    bool is_single_process_multi_device() const
    {
        return mp_lib == fft_mp_lib_none && (!ifields.empty() || !ofields.empty());
    }

    // devices used by the hipFFT plan, in that order
    // (params must be validated)
    std::vector<int> local_devices() const
    {
        // single-device and multi-process transforms use the current device
        if(!is_single_process_multi_device())
            return {rocfft_scoped_device::current_device()};
        if(ifields.empty())
            throw std::logic_error("hipfft_params::local_devices requires an input field");
        std::vector<int> ret;
        for(const auto& b : ifields.front().bricks)
            ret.push_back(b.device);
        return ret;
    }

    // hipfft Xt sub-format that corresponds to the input (resp. output) field of
    // single-process multi-device params; throws if the field can't be produced by hipFFT
    hipfftXtSubFormat xt_subformat(fft_io io) const
    {
        if(!is_single_process_multi_device())
            throw std::logic_error("xt_subformat requires single-process multi-device params");
        const auto& iofields = io == fft_io::fft_io_in ? ifields : ofields;
        if(iofields.size() != 1)
            throw std::runtime_error("hipFFT multi-device transforms need exactly one "
                                     + fft_enum_to_string(io) + " field");

        std::vector<hipfftXtSubFormat> candidates;
        if(nbatch > 1)
            candidates.push_back(placement == fft_placement_inplace ? HIPFFT_XT_FORMAT_INPLACE
                                 : io == fft_io::fft_io_in          ? HIPFFT_XT_FORMAT_INPUT
                                                                    : HIPFFT_XT_FORMAT_OUTPUT);
        else if(placement == fft_placement_inplace && dim() > 1)
            candidates = {HIPFFT_XT_FORMAT_INPLACE, HIPFFT_XT_FORMAT_INPLACE_SHUFFLED};

        for(const auto format : candidates)
        {
            // batched formats split the batch dimension (i.e., dimension 0)
            // unbatched formats split either slowest, leading length
            // dimension 1 (INPLACE), or second-slowest length dimension
            // 2 (INPLACE_SHUFFLED)
            const size_t split_dim = nbatch > 1 ? 0 : format == HIPFFT_XT_FORMAT_INPLACE ? 1 : 2;
            try
            {
                fft_params expected = *this;
                if(io == fft_io::fft_io_in)
                {
                    expected.set_slab_field<fft_io::fft_io_in>(split_dim, local_devices());
                    if(expected.ifields == iofields)
                        return format;
                }
                else
                {
                    expected.set_slab_field<fft_io::fft_io_out>(split_dim, local_devices());
                    if(expected.ofields == iofields)
                        return format;
                }
            }
            catch(const std::invalid_argument&)
            {
                // this format can't split the field over these devices
            }
        }
        throw std::runtime_error("no hipFFT multi-device layout matches the "
                                 + fft_enum_to_string(io) + " field");
    }

    void validate_fields() const override
    {
        validate_brick_volume();

        auto is_nonzero = [](size_t offset) { return offset != 0; };
        if(std::any_of(ioffset.begin(), ioffset.end(), is_nonzero)
           || std::any_of(ooffset.begin(), ooffset.end(), is_nonzero))
            throw std::runtime_error("hipFFT does not support non-zero offsets");

        // multi-process only works with batch-1 FFTs, as hipFFT has
        // no place in the API to communicate batch indexes for
        // bricks
        if(mp_lib != fft_mp_lib_none && nbatch > 1)
            throw std::runtime_error("multi-process FFTs require batch-1");

        if(mp_lib == fft_mp_lib_none)
        {
            if(is_single_process_multi_device())
            {
                // check that fields are consistent with what hipfft can do
                try
                {
                    const auto iformat = xt_subformat(fft_io::fft_io_in);
                    const auto oformat = xt_subformat(fft_io::fft_io_out);
                    // unbatched transforms go from INPLACE to INPLACE_SHUFFLED or the other way;
                    // both orders are deliberately accepted here for all transforms, to easily
                    // test whether or not plan creation succeeds with either backend
                    if(nbatch == 1
                       && !((iformat == HIPFFT_XT_FORMAT_INPLACE
                             && oformat == HIPFFT_XT_FORMAT_INPLACE_SHUFFLED)
                            || (iformat == HIPFFT_XT_FORMAT_INPLACE_SHUFFLED
                                && oformat == HIPFFT_XT_FORMAT_INPLACE)))
                        throw std::runtime_error("hipFFT does not support this pair of "
                                                 "multi-device input and output layouts");
                }
                catch(const std::runtime_error& e)
                {
                    throw std::runtime_error("Single-process, multi-device hipFFT cannot "
                                             "handle/produce the required fields: "
                                             + std::string(e.what()));
                }
            }
        }
        else if(!ifields.empty() || !ofields.empty())
        {
            // count bricks per rank
            std::map<int, size_t> rank_ibrick_count;
            std::map<int, size_t> rank_obrick_count;
            for(const auto& b : ifields.front().bricks)
                rank_ibrick_count[b.rank]++;
            for(const auto& b : ofields.front().bricks)
                rank_obrick_count[b.rank]++;

            // make sure there's only one input/output brick per rank
            auto count_is_one
                = [](const std::pair<int, size_t>& entry) { return entry.second == 1; };
            if(!std::all_of(rank_ibrick_count.begin(), rank_ibrick_count.end(), count_is_one)
               || !std::all_of(rank_obrick_count.begin(), rank_obrick_count.end(), count_is_one))
                throw std::runtime_error("multiple bricks per rank are not supported");

            // also ensure that each input brick maps to an output on same rank
            if(rank_ibrick_count != rank_obrick_count)
                throw std::runtime_error("input and output bricks do not match up");
        }
    }

    // Return the number of expected callback entries for supplied
    // fields.
    static size_t expected_callback_count(const std::vector<fft_field>& fields)
    {
        // If fields are not specified, we consider the input or
        // output to have a single brick (and thus expect a single
        // callback entry)
        if(fields.empty())
            return 1;
        return std::accumulate(fields.begin(),
                               fields.end(),
                               static_cast<size_t>(0),
                               [](size_t s, const fft_field& f) { return s + f.bricks.size(); });
    }
    fft_status set_funcptr_callbacks(std::vector<void*>* load_cb_func,
                                     std::vector<void*>* load_cb_data,
                                     std::vector<void*>* store_cb_func,
                                     std::vector<void*>* store_cb_data,
                                     size_t              load_cb_shared_mem_bytes  = 0,
                                     size_t              store_cb_shared_mem_bytes = 0) override
    {
        if(run_callbacks == fft_callback_type_funcptr)
        {
            if(!hipfft_transform_type)
                throw std::runtime_error("callbacks require a valid hipfftType");

            auto expected_load_cb_count  = expected_callback_count(ifields);
            auto expected_store_cb_count = expected_callback_count(ofields);
            check_callback_vec(load_cb_func, expected_load_cb_count, true);
            check_callback_vec(load_cb_data, expected_load_cb_count, false);
            check_callback_vec(store_cb_func, expected_store_cb_count, true);
            check_callback_vec(store_cb_data, expected_store_cb_count, false);

            hipfftXtCallbackType load_type  = HIPFFT_CB_UNDEFINED;
            hipfftXtCallbackType store_type = HIPFFT_CB_UNDEFINED;

            hipfftResult ret{HIPFFT_EXEC_FAILED};
            switch(*hipfft_transform_type)
            {
            case HIPFFT_R2C:
                load_type  = HIPFFT_CB_LD_REAL;
                store_type = HIPFFT_CB_ST_COMPLEX;
                break;
            case HIPFFT_D2Z:
                load_type  = HIPFFT_CB_LD_REAL_DOUBLE;
                store_type = HIPFFT_CB_ST_COMPLEX_DOUBLE;
                break;
            case HIPFFT_C2R:
                load_type  = HIPFFT_CB_LD_COMPLEX;
                store_type = HIPFFT_CB_ST_REAL;
                break;
            case HIPFFT_Z2D:
                load_type  = HIPFFT_CB_LD_COMPLEX_DOUBLE;
                store_type = HIPFFT_CB_ST_REAL_DOUBLE;
                break;
            case HIPFFT_C2C:
                load_type  = HIPFFT_CB_LD_COMPLEX;
                store_type = HIPFFT_CB_ST_COMPLEX;
                break;
            case HIPFFT_Z2Z:
                load_type  = HIPFFT_CB_LD_COMPLEX_DOUBLE;
                store_type = HIPFFT_CB_ST_COMPLEX_DOUBLE;
                break;
            default:
                throw std::runtime_error("Invalid execution type");
            }

            ret = hipfftXtSetCallback(plan,
                                      load_cb_func ? load_cb_func->data() : nullptr,
                                      load_type,
                                      load_cb_data ? load_cb_data->data() : nullptr);
            if(ret != HIPFFT_SUCCESS)
                return fft_status_from_hipfftparams(ret);

            ret = hipfftXtSetCallback(plan,
                                      store_cb_func ? store_cb_func->data() : nullptr,
                                      store_type,
                                      store_cb_data ? store_cb_data->data() : nullptr);
            if(ret != HIPFFT_SUCCESS)
                return fft_status_from_hipfftparams(ret);

            ret = hipfftXtSetCallbackSharedSize(plan, load_type, load_cb_shared_mem_bytes);
            if(ret != HIPFFT_SUCCESS)
                return fft_status_from_hipfftparams(ret);

            ret = hipfftXtSetCallbackSharedSize(plan, store_type, store_cb_shared_mem_bytes);
            if(ret != HIPFFT_SUCCESS)
                return fft_status_from_hipfftparams(ret);
        }
        return fft_status_success;
    }

    virtual fft_status execute(void** in, void** out) override
    {
        return execute(in[0], out[0]);
    };

    fft_status execute(void* ibuffer, void* obuffer)
    {
        hipfftResult ret{HIPFFT_EXEC_FAILED};

        // if we're doing multi-GPU, we need to use ExecDescriptor
        // methods to execute.
        if(is_single_process_multi_device())
        {
            // rotate between generic ExecDescriptor and specific
            // ExecDescriptorX2Y functions by hashing token (for
            // stability across reruns of test cases)
            //
            // the specific functions are only for the main transform
            // types expressible through the hipfftType enum
            bool generic_ExecDescriptor
                = !hipfft_transform_type || std::hash<std::string>()(token()) % 2;

            if(generic_ExecDescriptor)
            {
                ret = hipfftXtExecDescriptor(plan, xt_input, xt_output, direction);
            }
            else
            {
                switch(*hipfft_transform_type)
                {
                case HIPFFT_R2C:
                    ret = hipfftXtExecDescriptorR2C(plan, xt_input, xt_output);
                    break;
                case HIPFFT_C2R:
                    ret = hipfftXtExecDescriptorC2R(plan, xt_input, xt_output);
                    break;
                case HIPFFT_C2C:
                    ret = hipfftXtExecDescriptorC2C(plan, xt_input, xt_output, direction);
                    break;
                case HIPFFT_D2Z:
                    ret = hipfftXtExecDescriptorD2Z(plan, xt_input, xt_output);
                    break;
                case HIPFFT_Z2D:
                    ret = hipfftXtExecDescriptorZ2D(plan, xt_input, xt_output);
                    break;
                case HIPFFT_Z2Z:
                    ret = hipfftXtExecDescriptorZ2Z(plan, xt_input, xt_output, direction);
                }
            }
            return fft_status_from_hipfftparams(ret);
        }

        // otherwise, we have two ways to execute in hipFFT -
        // hipfftExecFOO and hipfftXtExec

        // Transforms that aren't supported by the hipfftType enum
        // require using the Xt method, but otherwise we hash the
        // token to decide how to execute this FFT.  we want test
        // cases to rotate between different execution APIs, but we also
        // need the choice of API to be stable across reruns of the
        // same test cases.
        if(!hipfft_transform_type || std::hash<std::string>()(token()) % 2)
        {
            ret = hipfftXtExec(plan, ibuffer, obuffer, direction);
        }
        else
        {
            try
            {
                switch(*hipfft_transform_type)
                {
                case HIPFFT_R2C:
                    ret = hipfftExecR2C(
                        plan,
                        (hipfftReal*)ibuffer,
                        (hipfftComplex*)(placement == fft_placement_inplace ? ibuffer : obuffer));
                    break;
                case HIPFFT_D2Z:
                    ret = hipfftExecD2Z(plan,
                                        (hipfftDoubleReal*)ibuffer,
                                        (hipfftDoubleComplex*)(placement == fft_placement_inplace
                                                                   ? ibuffer
                                                                   : obuffer));
                    break;
                case HIPFFT_C2R:
                    ret = hipfftExecC2R(
                        plan,
                        (hipfftComplex*)ibuffer,
                        (hipfftReal*)(placement == fft_placement_inplace ? ibuffer : obuffer));
                    break;
                case HIPFFT_Z2D:
                    ret = hipfftExecZ2D(plan,
                                        (hipfftDoubleComplex*)ibuffer,
                                        (hipfftDoubleReal*)(placement == fft_placement_inplace
                                                                ? ibuffer
                                                                : obuffer));
                    break;
                case HIPFFT_C2C:
                    ret = hipfftExecC2C(
                        plan,
                        (hipfftComplex*)ibuffer,
                        (hipfftComplex*)(placement == fft_placement_inplace ? ibuffer : obuffer),
                        direction);
                    break;
                case HIPFFT_Z2Z:
                    ret = hipfftExecZ2Z(plan,
                                        (hipfftDoubleComplex*)ibuffer,
                                        (hipfftDoubleComplex*)(placement == fft_placement_inplace
                                                                   ? ibuffer
                                                                   : obuffer),
                                        direction);
                    break;
                default:
                    throw std::runtime_error("Invalid execution type");
                }
            }
            catch(const std::exception& e)
            {
                std::cerr << e.what() << std::endl;
            }
            catch(...)
            {
                std::cerr << "unknown exception in execute(void* ibuffer, void* obuffer)"
                          << std::endl;
            }
        }
        return fft_status_from_hipfftparams(ret);
    }

    bool is_contiguous() const
    {
        // compute contiguous stride, dist and check that the actual
        // strides/dists match
        std::vector<size_t> contiguous_istride
            = compute_stride(ilength(),
                             {},
                             placement == fft_placement_inplace
                                 && transform_type == fft_transform_type_real_forward);
        std::vector<size_t> contiguous_ostride
            = compute_stride(olength(),
                             {},
                             placement == fft_placement_inplace
                                 && transform_type == fft_transform_type_real_inverse);
        if(istride != contiguous_istride || ostride != contiguous_ostride)
            return false;
        return compute_idist() == idist && compute_odist() == odist;
    }

    // call the hipFFT APIs to distribute data to multiple GPUs
    void multi_gpu_prepare(const std::vector<hostbuf>& /* unused */,
                           const std::vector<gpubuf>& ibuffer,
                           std::vector<void*>&        pibuffer,
                           std::vector<void*>&        pobuffer) override
    {
        if(!is_single_process_multi_device())
            return;

        // input data is on the device - copy it back to the host so
        // hipfftXtMemcpy can deal with it
        hostbuf input_host;
        input_host.alloc(ibuffer.front().size());
        const auto hip_ret = hipMemcpy(input_host.data(),
                                       ibuffer.front().data(),
                                       ibuffer.front().size(),
                                       hipMemcpyDeviceToHost);
        if(hip_ret != hipSuccess)
            throw hip_runtime_error("copy back to host failed", hip_ret);

        // allocate data on the multiple GPUs
        for(auto io : {fft_io::fft_io_in, fft_io::fft_io_out})
        {
            if(placement == fft_placement_inplace && io == fft_io::fft_io_out)
            {
                xt_output = hipfftLibXtDesc_wrapper_t::make_nonowned(xt_input.get_raw());
                continue;
            }
            auto& xt_desc = (io == fft_io::fft_io_in) ? xt_input : xt_output;
            if(xt_desc.alloc_with_err(plan, xt_subformat(io)) != HIPFFT_SUCCESS)
                throw std::runtime_error("hipfftXtMalloc failed for " + fft_enum_to_string(io)
                                         + " descriptor");
        }
        if(hipfftXtMemcpy(plan, xt_input, input_host.data(), HIPFFT_COPY_HOST_TO_DEVICE)
           != HIPFFT_SUCCESS)
            throw std::runtime_error("hipfftXtMemcpy failed");
        for(auto io : {fft_io::fft_io_in, fft_io::fft_io_out})
        {
            auto&       pbuffer = (io == fft_io::fft_io_in) ? pibuffer : pobuffer;
            const auto& xt_desc = (io == fft_io::fft_io_in) ? *xt_input : *xt_output;
            pbuffer.clear();
            std::copy_n(
                xt_desc.descriptor->data, xt_desc.descriptor->nGPUs, std::back_inserter(pbuffer));
        }
    }

    // call the hipFFT APIs to gather the data back from the multiple GPUs
    void multi_gpu_finalize(std::vector<hostbuf>& gathered_results_host,
                            std::vector<gpubuf>&  obuffer,
                            std::vector<void*>&   pobuffer) override
    {
        if(!is_single_process_multi_device())
            return;
        if(gathered_results_host.empty())
            throw std::invalid_argument(
                "hipfft_params::multi_gpu_finalize: given host-residing buffer does not exist.");
        if(otype == fft_array_type_complex_planar || otype == fft_array_type_hermitian_planar)
            throw std::logic_error("hipfft_params::multi_gpu_finalize: planar output data "
                                   "considered by current object.");
        auto&      output_host  = gathered_results_host.front();
        const auto req_min_size = obuffer_sizes()[0];
        if(output_host.size() < req_min_size)
        {
            std::ostringstream excpt_info;
            excpt_info << "hipfft_params::multi_gpu_finalize: given host-residing buffer is too "
                          "small for gathering the multi-device transform results.\n"
                       << "Buffer size is " << output_host.size() << ", required min size is "
                       << req_min_size << ".";
            throw std::invalid_argument(excpt_info.str());
        }

        if(hipfftXtMemcpy(plan, output_host.data(), xt_output, HIPFFT_COPY_DEVICE_TO_HOST)
           != HIPFFT_SUCCESS)
            throw std::runtime_error("hipfftXtMemcpy failed");

        // also leave the result on device, in obuffer (now pointed to by pobuffer), so it can be
        // reused as a single-device input (e.g., by a round-trip inverse)
        const auto hipret = hipMemcpy(obuffer.front().data(),
                                      output_host.data(),
                                      std::min(obuffer.front().size(), output_host.size()),
                                      hipMemcpyHostToDevice);
        if(hipret != hipSuccess)
            throw hip_runtime_error("finalizing hipMemcpy failed", hipret);

        pobuffer.clear();
        pobuffer.push_back(obuffer.front().data());
    }

private:
    // hipFFT provides multiple ways to create FFT plans:
    // - hipfftPlan1d/2d/3d (combined allocate + init for specific dim)
    // - hipfftPlanMany (combined allocate + init with dim as param)
    // - hipfftCreate + hipfftMakePlan1d/2d/3d (separate alloc + init for specific dim)
    // - hipfftCreate + hipfftMakePlanMany (separate alloc + init with dim as param)
    // - hipfftCreate + hipfftMakePlanMany64 (separate alloc + init with dim as param, 64-bit)
    // - hipfftCreate + hipfftXtMakePlanMany (separate alloc + init with separate i/o/exec types)
    //
    // Rotate through the choices for better test coverage.
    enum PlanCreateAPI
    {
        PLAN_Nd,
        PLAN_MANY,
        CREATE_MAKE_PLAN_Nd,
        CREATE_MAKE_PLAN_MANY,
        CREATE_MAKE_PLAN_MANY64,
        CREATE_XT_MAKE_PLAN_MANY,
    };

    // check that worksize estimates can be successfully queried with or without a valid plan
    hipfftResult_t check_worksize_estimate()
    {
        hipfftResult_t ret{HIPFFT_INTERNAL_ERROR};
        if(!hipfft_transform_type)
        {
            throw std::runtime_error("Estimating worksize requires a valid type of transform");
        }
        std::vector<size_t> worksize_estimate(get_num_used_gpus(), absurd_init_worksize_estimate);
        switch(get_create_type())
        {
        case CREATE_MAKE_PLAN_Nd:
        {
            switch(dim())
            {
            case 1:
                if(plan == INVALID_HIPFFT_PLAN_HANDLE)
                    ret = hipfftEstimate1d(
                        int_length[0], *hipfft_transform_type, nbatch, worksize_estimate.data());
                else
                    ret = hipfftGetSize1d(plan,
                                          int_length[0],
                                          *hipfft_transform_type,
                                          nbatch,
                                          worksize_estimate.data());
                break;
            case 2:
                if(plan == INVALID_HIPFFT_PLAN_HANDLE)
                    ret = hipfftEstimate2d(int_length[0],
                                           int_length[1],
                                           *hipfft_transform_type,
                                           worksize_estimate.data());
                else
                    ret = hipfftGetSize2d(plan,
                                          int_length[0],
                                          int_length[1],
                                          *hipfft_transform_type,
                                          worksize_estimate.data());
                break;
            case 3:
                if(plan == INVALID_HIPFFT_PLAN_HANDLE)
                    ret = hipfftEstimate3d(int_length[0],
                                           int_length[1],
                                           int_length[2],
                                           *hipfft_transform_type,
                                           worksize_estimate.data());
                else
                    ret = hipfftGetSize3d(plan,
                                          int_length[0],
                                          int_length[1],
                                          int_length[2],
                                          *hipfft_transform_type,
                                          worksize_estimate.data());
                break;
            default:
                throw std::runtime_error("invalid dim");
            }
            break;
        }
        case CREATE_MAKE_PLAN_MANY:
        {
            auto layout_args = get_advanced_layout_args<int>();
            if(plan == INVALID_HIPFFT_PLAN_HANDLE)
                ret = hipfftEstimateMany(
                    dim(),
                    int_length.data(),
                    const_cast<int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
                    layout_args.istride_arg,
                    layout_args.idist_arg,
                    const_cast<int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
                    layout_args.ostride_arg,
                    layout_args.odist_arg,
                    *hipfft_transform_type,
                    nbatch,
                    worksize_estimate.data());
            else
                ret = hipfftGetSizeMany(
                    plan,
                    dim(),
                    int_length.data(),
                    const_cast<int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
                    layout_args.istride_arg,
                    layout_args.idist_arg,
                    const_cast<int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
                    layout_args.ostride_arg,
                    layout_args.odist_arg,
                    *hipfft_transform_type,
                    nbatch,
                    worksize_estimate.data());
            break;
        }
        case CREATE_MAKE_PLAN_MANY64:
        {
            if(plan == INVALID_HIPFFT_PLAN_HANDLE)
            {
                // no direct equivalent in estimate-fetching APIs
                std::for_each(worksize_estimate.begin(),
                              worksize_estimate.end(),
                              [](decltype(worksize_estimate)::value_type& val) { val = 0; });
                ret = HIPFFT_SUCCESS;
            }
            else
            {
                auto layout_args = get_advanced_layout_args<long long int>();
                ret              = hipfftGetSizeMany64(
                    plan,
                    dim(),
                    ll_length.data(),
                    const_cast<long long int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
                    layout_args.istride_arg,
                    layout_args.idist_arg,
                    const_cast<long long int*>(
                        layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
                    layout_args.ostride_arg,
                    layout_args.odist_arg,
                    *hipfft_transform_type,
                    nbatch,
                    worksize_estimate.data());
            }
            break;
        }
        case CREATE_XT_MAKE_PLAN_MANY:
        {
            if(plan == INVALID_HIPFFT_PLAN_HANDLE)
            {
                // no direct equivalent in estimate-fetching APIs
                std::for_each(worksize_estimate.begin(),
                              worksize_estimate.end(),
                              [](decltype(worksize_estimate)::value_type& val) { val = 0; });
                ret = HIPFFT_SUCCESS;
            }
            else
            {
                auto executionType = get_xt_api_execution_type();
                auto layout_args   = get_advanced_layout_args<long long int>();
                ret                = hipfftXtGetSizeMany(
                    plan,
                    dim(),
                    ll_length.data(),
                    const_cast<long long int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
                    layout_args.istride_arg,
                    layout_args.idist_arg,
                    inputType,
                    const_cast<long long int*>(
                        layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
                    layout_args.ostride_arg,
                    layout_args.odist_arg,
                    outputType,
                    nbatch,
                    worksize_estimate.data(),
                    executionType);
            }
            break;
        }
        case PLAN_Nd:
        case PLAN_MANY:
        default:
        {
            // should be indirectly disabled via get_create_type()
            return HIPFFT_INTERNAL_ERROR;
        }
        }
        // check that the value(s) of worksize_estimate were actually set, assuming that
        // setting a worksize_estimate equal to absurd_init_worksize_estimate by hipFFT
        // cannot be considered "correct".
        // Note: worksize_estimate value(s) are *not* guaranteed to be greater than or equal
        // to the actual value(s) of the work area(s), queriable after plan generation via
        // hipfftGetSize.
        if(ret == HIPFFT_SUCCESS)
        {
            // the estimate can't have any knowledge about the number of GPUs being used if
            // the plan wasn't created first
            const size_t num_values_to_check
                = plan == INVALID_HIPFFT_PLAN_HANDLE ? 1 : worksize_estimate.size();
            for(size_t idx = 0; ret == HIPFFT_SUCCESS && idx < num_values_to_check; idx++)
            {
                ret = worksize_estimate[idx] != absurd_init_worksize_estimate
                          ? HIPFFT_SUCCESS
                          : HIPFFT_INTERNAL_ERROR;
            }
        }
        return ret;
    }

    // provide a work area to a successfully generated plan
    hipfftResult_t set_externally_managed_work_areas()
    {
        std::vector<size_t> req_workarea_sizes(get_num_used_gpus(), absurd_init_worksize_estimate);
        hipfftResult_t      ret = hipfftGetSize(plan, req_workarea_sizes.data());
        if(ret != HIPFFT_SUCCESS)
        {
            return ret;
        }
        else if(std::any_of(req_workarea_sizes.begin(),
                            req_workarea_sizes.end(),
                            [](const decltype(req_workarea_sizes)::value_type& val) {
                                return val == absurd_init_worksize_estimate;
                            }))
        {
            return HIPFFT_INTERNAL_ERROR;
        }
        // req_workarea_sizes are known and validated
        // check if the current externally_managed_workareas (indexed by device) can be used as is
        const size_t device_count = rocfft_scoped_device::device_count();
        if(externally_managed_workareas.size() < device_count)
            externally_managed_workareas.resize(device_count);
        std::vector<void*> workareas(get_num_used_gpus(), nullptr);
        const auto         workarea_devices = local_devices();
        for(size_t workarea_idx = 0; workarea_idx < get_num_used_gpus(); workarea_idx++)
        {
            const auto req_size = req_workarea_sizes[workarea_idx];
            const auto device   = workarea_devices[workarea_idx];
            auto&      buf      = externally_managed_workareas[device];
            if(buf.size() < req_size)
            {
                rocfft_scoped_device dev(device);
                if(buf.alloc(req_size) != hipSuccess)
                {
                    return HIPFFT_ALLOC_FAILED;
                }
            }
            workareas[workarea_idx] = buf.data();
        }
        if(get_num_used_gpus() > 1)
        {
            ret = hipfftXtSetWorkArea(plan, workareas.data());
        }
        else
        {
            ret = hipfftSetWorkArea(plan, workareas[0]);
        }
        if(ret == HIPFFT_SUCCESS)
        {
            // the above "SetWorkArea" frees auto_allocated worksizes (if any)
            auto_allocated_worksizes.clear();
        }
        return ret;
    }

    // return true if we need to use hipFFT APIs that separate plan
    // allocation and plan init
    bool need_separate_create_make() const
    {
        // several features require API calls between create + init:
        // - result scaling
        // - multi-GPU
        // - disabling auto work buffer alloc
        // - JIT callbacks
        return scale_factor != 1.0 || is_single_process_multi_device() || mp_lib != fft_mp_lib_none
               || auto_allocate == fft_auto_allocation_off || run_callbacks == fft_callback_type_jit
               || vram_footprint_workspace_probe_mode;
    }

    // Not all plan options work with all creation types.  Return a
    // suitable plan creation type for the current FFT parameters.
    int get_create_type()
    {
        bool contiguous = is_contiguous();
        bool batched    = nbatch > 1;

        std::vector<PlanCreateAPI> allowed_apis;

        // half-precision requires XtMakePlanMany
        if(precision == fft_precision_half)
        {
            allowed_apis.push_back(CREATE_XT_MAKE_PLAN_MANY);
        }
        else
        {
            // separate alloc + init "Many" APIs are always allowed
            // Note: for multi-device unbatched FFT, the CREATE_*_MANY should be
            // avoided (ambiguities about expected data distributions)
            if(get_num_used_gpus() == 1 || batched)
            {
                allowed_apis.push_back(CREATE_MAKE_PLAN_MANY);
                allowed_apis.push_back(CREATE_MAKE_PLAN_MANY64);
                allowed_apis.push_back(CREATE_XT_MAKE_PLAN_MANY);

                if(!need_separate_create_make())
                    allowed_apis.push_back(PLAN_MANY);
            }

            // non-many APIs are only allowed if FFT is contiguous, and
            // only the 1D API allows for batched FFTs.
            if(contiguous && (!batched || dim() == 1))
            {
                if(!need_separate_create_make())
                    allowed_apis.push_back(PLAN_Nd);
                allowed_apis.push_back(CREATE_MAKE_PLAN_Nd);
            }
        }

        // hash the token to decide how to create this FFT.  we want
        // test cases to rotate between different create APIs, but we
        // also need the choice of API to be stable across reruns of
        // the same test cases.
        return allowed_apis[std::hash<std::string>()(token()) % allowed_apis.size()];
    }

    // call hipfftPlan* functions
    hipfftResult_t create_plan_Nd()
    {
        auto ret = HIPFFT_INVALID_PLAN;
        switch(dim())
        {
        case 1:
            ret = hipfftPlan1d(&plan, int_length[0], *hipfft_transform_type, nbatch);
            break;
        case 2:
            ret = hipfftPlan2d(&plan, int_length[0], int_length[1], *hipfft_transform_type);
            break;
        case 3:
            ret = hipfftPlan3d(
                &plan, int_length[0], int_length[1], int_length[2], *hipfft_transform_type);
            break;
        default:
            throw std::runtime_error("invalid dim");
        }
        return ret;
    }
    hipfftResult_t create_plan_many()
    {
        auto layout_args = get_advanced_layout_args<int>();
        auto ret
            = hipfftPlanMany(&plan,
                             dim(),
                             int_length.data(),
                             const_cast<int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
                             layout_args.istride_arg,
                             layout_args.idist_arg,
                             const_cast<int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
                             layout_args.ostride_arg,
                             layout_args.odist_arg,
                             *hipfft_transform_type,
                             nbatch);
        return ret;
    }

    hipfftResult_t set_jit_callbacks()
    {
        if(run_callbacks != fft_callback_type_jit)
        {
            return HIPFFT_SUCCESS;
        }
        hipfftResult_t       ret{HIPFFT_INVALID_PLAN};
        hipfftXtCallbackType cbtype = HIPFFT_CB_UNDEFINED;
        switch(itype)
        {
        case fft_array_type_complex_interleaved:
        case fft_array_type_hermitian_interleaved:
        {
            switch(precision)
            {
            case fft_precision_single:
                cbtype = HIPFFT_CB_LD_COMPLEX;
                break;
            case fft_precision_double:
                cbtype = HIPFFT_CB_LD_COMPLEX_DOUBLE;
                break;
            case fft_precision_half:
                throw std::runtime_error("half-precision callbacks are not supported");
            }
            break;
        }
        case fft_array_type_real:
        {
            switch(precision)
            {
            case fft_precision_single:
                cbtype = HIPFFT_CB_LD_REAL;
                break;
            case fft_precision_double:
                cbtype = HIPFFT_CB_LD_REAL_DOUBLE;
                break;
            case fft_precision_half:
                throw std::runtime_error("half-precision callbacks are not supported");
            }
            break;
        }
        case fft_array_type_complex_planar:
        case fft_array_type_hermitian_planar:
        case fft_array_type_unset:
        {
            throw std::runtime_error("unsupported data type for load callback");
        }
        }

        check_jit_callback_state();
        load_jit_cb_data_ptrs = load_jit_cb_state->get_raw_data_ptrs();
        ret                   = hipfftXtSetJITCallback(plan,
                                     load_jit_cb_state->symbol,
                                     load_jit_cb_state->func.data(),
                                     load_jit_cb_state->func.size(),
                                     cbtype,
                                     load_jit_cb_data_ptrs.data());
        if(ret != HIPFFT_SUCCESS)
            return ret;

        switch(otype)
        {
        case fft_array_type_complex_interleaved:
        case fft_array_type_hermitian_interleaved:
        {
            switch(precision)
            {
            case fft_precision_single:
                cbtype = HIPFFT_CB_ST_COMPLEX;
                break;
            case fft_precision_double:
                cbtype = HIPFFT_CB_ST_COMPLEX_DOUBLE;
                break;
            case fft_precision_half:
                throw std::runtime_error("half-precision callbacks are not supported");
            }
            break;
        }
        case fft_array_type_real:
        {
            switch(precision)
            {
            case fft_precision_single:
                cbtype = HIPFFT_CB_ST_REAL;
                break;
            case fft_precision_double:
                cbtype = HIPFFT_CB_ST_REAL_DOUBLE;
                break;
            case fft_precision_half:
                throw std::runtime_error("half-precision callbacks are not supported");
            }
            break;
        }
        case fft_array_type_complex_planar:
        case fft_array_type_hermitian_planar:
        case fft_array_type_unset:
        {
            throw std::runtime_error("unsupported data type for store callback");
        }
        }
        store_jit_cb_data_ptrs = store_jit_cb_state->get_raw_data_ptrs();
        ret                    = hipfftXtSetJITCallback(plan,
                                     store_jit_cb_state->symbol,
                                     store_jit_cb_state->func.data(),
                                     store_jit_cb_state->func.size(),
                                     cbtype,
                                     store_jit_cb_data_ptrs.data());
        return ret;
    }

    // call hipfftCreate + hipfftMake* functions, inserting calls to
    // relevant pre-Make APIs (scale factor, XtSetGPUs)
    hipfftResult_t create_with_pre_make()
    {
        hipfftResult_t ret{HIPFFT_INVALID_PLAN};
        if(auto_allocate == fft_auto_allocation_off)
        {
            ret = check_worksize_estimate(); // read worksize estimate before plan creation
            if(ret != HIPFFT_SUCCESS)
                return ret;
        }
        ret = hipfftCreate(&plan);
        if(ret != HIPFFT_SUCCESS)
            return ret;
        if(scale_factor != 1.0)
        {
            ret = hipfftExtPlanScaleFactor(plan, scale_factor);
            if(ret != HIPFFT_SUCCESS)
                return ret;
        }
        if(is_single_process_multi_device())
        {
            auto       GPUs         = local_devices();
            const auto device_count = rocfft_scoped_device::device_count();
            for(const int device : GPUs)
            {
                if(device < 0 || device >= device_count)
                    throw std::runtime_error("invalid device ID " + std::to_string(device) + " ("
                                             + std::to_string(device_count)
                                             + " devices available)");
            }

            ret = hipfftXtSetGPUs(plan, static_cast<int>(GPUs.size()), GPUs.data());
            if(ret != HIPFFT_SUCCESS)
                return ret;
        }
        if(mp_lib == fft_mp_lib_mpi)
        {
#ifdef HIPFFT_MPI_ENABLE
            ret = hipfftMpAttachComm(plan, HIPFFT_COMM_MPI, mp_comm);
            if(ret != HIPFFT_SUCCESS)
                return ret;

            int mpi_rank = 0;
            MPI_Comm_rank(*static_cast<MPI_Comm*>(mp_comm), &mpi_rank);

            const auto& in_bricks  = ifields.front().bricks;
            const auto& out_bricks = ofields.front().bricks;

            // find the input/output brick for this rank
            auto curr_rank_brick = [mpi_rank](const fft_brick& b) { return b.rank == mpi_rank; };
            auto in_brick  = std::find_if(in_bricks.begin(), in_bricks.end(), curr_rank_brick);
            auto out_brick = std::find_if(out_bricks.begin(), out_bricks.end(), curr_rank_brick);

            if(in_brick != in_bricks.end() && out_brick != out_bricks.end())
            {
                std::vector<long long int> input_lower;
                std::vector<long long int> input_upper;
                std::vector<long long int> output_lower;
                std::vector<long long int> output_upper;
                std::vector<long long int> input_stride;
                std::vector<long long int> output_stride;

                // convert brick info to long long int for hipFFT
                auto convert_intvec
                    = [](const std::vector<size_t>& in, std::vector<long long int>& out) {
                          // start with index 1 because hipFFT only wants to be
                          // told about FFT dimensions, not batch dimension
                          for(size_t i = 1; i < in.size(); ++i)
                              out.push_back(static_cast<long long int>(in[i]));
                      };
                convert_intvec(in_brick->lower, input_lower);
                convert_intvec(in_brick->upper, input_upper);
                convert_intvec(out_brick->lower, output_lower);
                convert_intvec(out_brick->upper, output_upper);
                convert_intvec(in_brick->stride, input_stride);
                convert_intvec(out_brick->stride, output_stride);

                ret = hipfftXtSetDistribution(plan,
                                              static_cast<int>(dim()),
                                              input_lower.data(),
                                              input_upper.data(),
                                              output_lower.data(),
                                              output_upper.data(),
                                              input_stride.data(),
                                              output_stride.data());
            }
            if(ret != HIPFFT_SUCCESS)
                return ret;
#else
            throw std::runtime_error("MPI is not enabled");
#endif
        }
        if(auto_allocate == fft_auto_allocation_off)
        {
            ret = check_worksize_estimate(); // read worksize estimate again after plan creation
            if(ret != HIPFFT_SUCCESS)
                return ret;
        }
        ret = set_jit_callbacks();
        if(ret != HIPFFT_SUCCESS)
            return ret;
        if(is_preventing_auto_allocation_at_generation())
        {
            ret = hipfftSetAutoAllocation(plan, 0);
        }

        return ret;
    }

    hipfftResult_t create_make_plan_Nd()
    {
        auto ret = create_with_pre_make();

        if(ret != HIPFFT_SUCCESS)
            return ret;
        // do not register plan's worksizes as "auto-allocated" if auto-allocation was explicitly prevented
        std::vector<size_t> tmp_worksize(get_num_used_gpus());
        size_t*             worksize_ptr = is_preventing_auto_allocation_at_generation()
                                               ? tmp_worksize.data()
                                               : auto_allocated_worksizes.data();
        switch(dim())
        {
        case 1:
            return hipfftMakePlan1d(
                plan, int_length[0], *hipfft_transform_type, nbatch, worksize_ptr);
        case 2:
            return hipfftMakePlan2d(
                plan, int_length[0], int_length[1], *hipfft_transform_type, worksize_ptr);
        case 3:
            return hipfftMakePlan3d(plan,
                                    int_length[0],
                                    int_length[1],
                                    int_length[2],
                                    *hipfft_transform_type,
                                    worksize_ptr);
        default:
            throw std::runtime_error("invalid dim");
        }
    }

    hipfftResult_t create_make_plan_many()
    {
        auto ret = create_with_pre_make();
        if(ret != HIPFFT_SUCCESS)
            return ret;
        // do not register plan's worksizes as "auto-allocated" if auto-allocation was explicitly prevented
        std::vector<size_t> tmp_worksize(get_num_used_gpus());
        size_t*             worksize_ptr = is_preventing_auto_allocation_at_generation()
                                               ? tmp_worksize.data()
                                               : auto_allocated_worksizes.data();

        auto layout_args = get_advanced_layout_args<int>();

        return hipfftMakePlanMany(
            plan,
            dim(),
            int_length.data(),
            const_cast<int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
            layout_args.istride_arg,
            layout_args.idist_arg,
            const_cast<int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
            layout_args.ostride_arg,
            layout_args.odist_arg,
            *hipfft_transform_type,
            nbatch,
            worksize_ptr);
    }

    hipfftResult_t create_make_plan_many64()
    {
        auto ret = create_with_pre_make();
        if(ret != HIPFFT_SUCCESS)
            return ret;

        // do not register plan's worksizes as "auto-allocated" if auto-allocation was explicitly prevented
        std::vector<size_t> tmp_worksize(get_num_used_gpus());
        size_t*             worksize_ptr = is_preventing_auto_allocation_at_generation()
                                               ? tmp_worksize.data()
                                               : auto_allocated_worksizes.data();
        auto                layout_args  = get_advanced_layout_args<long long int>();
        return hipfftMakePlanMany64(
            plan,
            dim(),
            ll_length.data(),
            const_cast<long long int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
            layout_args.istride_arg,
            layout_args.idist_arg,
            const_cast<long long int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
            layout_args.ostride_arg,
            layout_args.odist_arg,
            *hipfft_transform_type,
            nbatch,
            worksize_ptr);
    }

    hipDataType get_xt_api_execution_type() const
    {
        // execution type is always complex, matching the precision
        // of the transform
        // Initializing as double by default
        hipDataType ret = HIP_C_64F;
        switch(precision)
        {
        case fft_precision_half:
            ret = HIP_C_16F;
            break;
        case fft_precision_single:
            ret = HIP_C_32F;
            break;
        case fft_precision_double:
            ret = HIP_C_64F;
            break;
        default:
            throw std::runtime_error("Invalid precision");
        }
        return ret;
    }

    hipfftResult_t create_xt_make_plan_many()
    {
        auto ret = create_with_pre_make();
        if(ret != HIPFFT_SUCCESS)
            return ret;

        // do not register plan's worksizes as "auto-allocated" if auto-allocation was explicitly prevented
        std::vector<size_t> tmp_worksize(get_num_used_gpus());
        size_t*             worksize_ptr  = is_preventing_auto_allocation_at_generation()
                                                ? tmp_worksize.data()
                                                : auto_allocated_worksizes.data();
        auto                executionType = get_xt_api_execution_type();
        auto                layout_args   = get_advanced_layout_args<long long int>();
        return hipfftXtMakePlanMany(
            plan,
            dim(),
            ll_length.data(),
            const_cast<long long int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
            layout_args.istride_arg,
            layout_args.idist_arg,
            inputType,
            const_cast<long long int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
            layout_args.ostride_arg,
            layout_args.odist_arg,
            outputType,
            nbatch,
            worksize_ptr,
            executionType);
    }
    static constexpr size_t absurd_init_worksize_estimate  = std::numeric_limits<size_t>::max();
    bool                    final_attempt_at_plan_creation = false;
    bool                    vram_footprint_workspace_probe_mode = false;

    size_t get_num_used_gpus() const
    {
        return local_devices().size();
    }

    template <
        typename T,
        std::enable_if_t<std::is_same_v<T, int> || std::is_same_v<T, long long int>, bool> = true>
    struct advanced_layout_args
    {
        hipfft_ionembed_t<T> io_nembed;
        T                    istride_arg, ostride_arg, idist_arg, odist_arg;
    };

    template <typename T>
    advanced_layout_args<T> get_advanced_layout_args()
    {
        // Allow nullptr to be used for inembed and onembed ~50% of the time it can be
        // used to ensure testing thereof.
        // (using a hash of the token as "random" variable to avoid dependencies on
        // externally-defined variables and repeatability)
        std::hash<std::string> hasher;
        // NOTES:
        // - hipFFT requires (inembed == nullptr) == (onembed == nullptr);
        // - {i,o}stride are ignored if (inembed == nullptr) && (onembed == nullptr).
        //   (That is accounted for by the constructor of hipfft_ionembed_t<T> objects)
        // - {i,o}dist are ignored if (inembed == nullptr) && (onembed == nullptr).
        //   (That is NOT accounted for by the constructor of hipfft_ionembed_t<T> objects
        //    which is unaware of intended distances)
        auto       tmp = token();
        const bool use_nullptr_for_default_nembed
            = idist
                  == default_distance(transform_type, placement, fft_io::fft_io_in, length, nbatch)
              && odist
                     == default_distance(
                         transform_type, placement, fft_io::fft_io_out, length, nbatch)
              && hasher(tmp) % 2 == 1;

        advanced_layout_args<T> ret;
        ret.io_nembed = hipfft_ionembed_t<T>(istride,
                                             ostride,
                                             length,
                                             transform_type,
                                             placement,
                                             use_nullptr_for_default_nembed,
                                             use_nullptr_for_default_nembed);
        if(!ret.io_nembed.get_nembed(fft_io::fft_io_in)
           && !ret.io_nembed.get_nembed(fft_io::fft_io_out))
        {
            // istride, ostride, idist, and odist arguments are supposed to be *ignored*
            // by hipFFT if inembed and onembed arguments are both null.
            // --> use completely arbitrary (positive) values to test that behavior
            std::uniform_int_distribution<T> positive_int_distr(1, std::numeric_limits<T>::max());
            std::mt19937                     prng(hasher(tmp));
            ret.istride_arg = positive_int_distr(prng);
            ret.ostride_arg = positive_int_distr(prng);
            ret.idist_arg   = positive_int_distr(prng);
            ret.odist_arg   = positive_int_distr(prng);
        }
        else
        {
            ret.istride_arg = ret.io_nembed.get_elementary_stride(fft_io::fft_io_in);
            ret.ostride_arg = ret.io_nembed.get_elementary_stride(fft_io::fft_io_out);
            ret.idist_arg   = idist;
            ret.odist_arg   = odist;
        }
        return ret;
    }
};

#endif
