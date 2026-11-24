// Copyright (C) 2016 - 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "plan.h"
#include "../../shared/arithmetic.h"
#include "../../shared/array_predicate.h"
#include "../../shared/device_properties.h"
#include "../../shared/environment.h"
#include "../../shared/precision_type.h"
#include "../../shared/ptrdiff.h"
#include "../../shared/rocfft_params.h"
#include "assignment_policy.h"
#include "enum_printer.h"
#include "function_pool.h"
#include "hip/hip_runtime_api.h"
#include "logging.h"
#include "node_factory.h"
#include "rocfft/rocfft-version.h"
#include "rocfft/rocfft.h"
#include "rocfft_current_function.h"
#include "rocfft_exception.h"
#include "rocfft_mpi.h"
#include "rocfft_ostream.hpp"
#include "rtc_kernel.h"
#include "solution_map.h"
#include "tree_node.h"
#include "tuning_helper.h"
#include "tuning_plan_tuner.h"

#include <algorithm>
#include <assert.h>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef ROCFFT_MPI_ENABLE
#include <type_traits>
#include <typeinfo>
#endif

#define TO_STR2(x) #x
#define TO_STR(x) TO_STR2(x)

// clang-format off
const char* ROCFFT_VERSION_STRING = (TO_STR(rocfft_version_major) "." \
                                     TO_STR(rocfft_version_minor) "." \
                                     TO_STR(rocfft_version_patch) "." \
                                     TO_STR(rocfft_version_tweak) );
// clang-format on

constexpr bool dft_is_real(rocfft_transform_type fft_type)
{
    return fft_type == rocfft_transform_type_real_forward
           || fft_type == rocfft_transform_type_real_inverse;
}
constexpr bool dft_is_complex(rocfft_transform_type fft_type)
{
    return fft_type == rocfft_transform_type_complex_forward
           || fft_type == rocfft_transform_type_complex_inverse;
}
constexpr bool dft_is_forward(rocfft_transform_type fft_type)
{
    return fft_type == rocfft_transform_type_complex_forward
           || fft_type == rocfft_transform_type_real_forward;
}
constexpr bool dft_is_inverse(rocfft_transform_type fft_type)
{
    return fft_type == rocfft_transform_type_complex_inverse
           || fft_type == rocfft_transform_type_real_inverse;
}

rocfft_status rocfft_plan_description_set_scale_factor(rocfft_plan_description description,
                                                       const double            scale_factor)
try
{
    log_trace(__func__, "description", description, "scale", scale_factor);
    if(!std::isfinite(scale_factor))
        return rocfft_status_invalid_arg_value;
    description->storeOps.scale_factor = scale_factor;
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

static size_t offset_count(rocfft_array_type type)
{
    // planar data has 2 sets of offsets, otherwise we have one
    return type == rocfft_array_type_complex_planar || type == rocfft_array_type_hermitian_planar
               ? 2
               : 1;
}

namespace
{
    // functor to search for bricks on a comm rank, in a container of bricks
    // sorted by comm rank
    struct match_comm_rank
    {
        bool operator()(const rocfft_brick_t& b, int comm_rank) const
        {
            return b.location.comm_rank < comm_rank;
        }
        bool operator()(int comm_rank, const rocfft_brick_t& b) const
        {
            return comm_rank < b.location.comm_rank;
        }
    };

}

std::optional<rocfft_location_t>
    rocfft_plan_description_t::expected_undistributed_location_for(io_data_label io) const
{
    if(io != io_data_label::INPUT && io != io_data_label::OUTPUT)
        throw std::invalid_argument("Invalid argument value given to " + ROCFFT_CURRENT_FUNCTION);
    const auto& io_fields = io == io_data_label::INPUT ? inFields : outFields;
    if(io_fields.empty())
        return get_current_location();
    // Undistributed I/O data iff only one brick per field.
    std::optional<rocfft_location_t> ret;
    if(io_fields.size() == 1 && io_fields[0].num_bricks() == 1)
        ret = std::make_optional<rocfft_location_t>(io_fields[0].get_brick(0).location);
    return ret;
}

bool rocfft_plan_description_t::has_undistributed_io_on_current_location() const
{
    const auto input_loc = expected_undistributed_location_for(io_data_label::INPUT);
    if(!input_loc)
        return false;
    const auto output_loc = expected_undistributed_location_for(io_data_label::OUTPUT);
    if(!output_loc || *output_loc != *input_loc)
        return false;
    return *input_loc == get_current_location();
}

const data_set_t& rocfft_plan_description_t::undistributed_layout_for(io_data_label io) const
{
    if(io != io_data_label::INPUT && io != io_data_label::OUTPUT)
        throw std::invalid_argument("Invalid argument value given to " + ROCFFT_CURRENT_FUNCTION);

    const auto& io_field = io == io_data_label::INPUT ? inFields : outFields;
    if(io_field.size() > 1 || (io_field.size() == 1 && io_field[0].num_bricks() > 1))
        throw std::logic_error(ROCFFT_CURRENT_FUNCTION
                               + " cannot be used with multi-field or multi-brick descriptions.");

    if(io_field.size() == 1 && io_field[0].num_bricks() == 1)
        return io_field[0].get_brick(0).layout;

    return io == io_data_label::INPUT ? input_layout : output_layout;
}

size_t rocfft_plan_t::AddMultiPlanItem(std::unique_ptr<MultiPlanItem>&& item,
                                       const std::vector<size_t>&       antecedents)
{
    // ensure antecedents all exist
    if(std::any_of(antecedents.begin(), antecedents.end(), [=, this](size_t i) {
           return i >= multiPlan.size();
       }))
        throw std::runtime_error("antecedent does not exist");

    item->local_comm_rank = desc.get_local_comm_rank();

    multiPlan.emplace_back(std::move(item));
    multiPlanAntecedents.emplace_back(antecedents);

    // return index of new item
    return multiPlan.size() - 1;
}

void rocfft_plan_t::AddAntecedent(size_t itemIdx, size_t antecedentIdx)
{
    // We're not implementing full dependency cycle checks but at least
    // we can check for obvious errors.
    if(itemIdx >= multiPlan.size() || antecedentIdx >= multiPlan.size() || itemIdx == antecedentIdx)
        throw std::runtime_error("invalid antecedent during plan creation");

    auto& antecedents = multiPlanAntecedents[itemIdx];
    if(std::find(antecedents.begin(), antecedents.end(), antecedentIdx) == antecedents.end())
        antecedents.push_back(antecedentIdx);
}

std::vector<size_t> rocfft_plan_t::WorkBufBytesPerDevice() const
{
    return tempBufferUserAllocs;
}

rocfft_status rocfft_plan_description_set_comm(rocfft_plan_description description,
                                               rocfft_comm_type        comm_type,
                                               void*                   comm_handle)
try
{
    log_trace(
        __func__, "description", description, "comm_type", comm_type, "comm_handle", comm_handle);

    // If you say that you're going to give us a communicator, please don't give us a null
    // pointer.
    if(comm_type != rocfft_comm_none && comm_handle == nullptr)
    {
        return rocfft_status_invalid_arg_value;
    }

    description->comm_type = comm_type;

    switch(description->comm_type)
    {
    case rocfft_comm_none:
    {
#ifdef ROCFFT_MPI_ENABLE
        description->mpi_comm.free();
#endif
        break;
    }
#ifdef ROCFFT_MPI_ENABLE
    case rocfft_comm_mpi:
    {
        // duplicate the user-provided MPI communicator and set
        // our own error policy on it
        description->mpi_comm.duplicate(*static_cast<MPI_Comm*>(comm_handle));
        auto mpiret = MPI_Comm_set_errhandler(description->mpi_comm, MPI_ERRORS_RETURN);
        if(mpiret != MPI_SUCCESS)
            return rocfft_status_failure;
        break;
    }
#endif
    default:
        return rocfft_status_failure;
    }
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_description_set_data_layout(rocfft_plan_description description,
                                                      const rocfft_array_type in_array_type,
                                                      const rocfft_array_type out_array_type,
                                                      const size_t*           in_offsets,
                                                      const size_t*           out_offsets,
                                                      const size_t            in_strides_size,
                                                      const size_t*           in_strides,
                                                      const size_t            in_distance,
                                                      const size_t            out_strides_size,
                                                      const size_t*           out_strides,
                                                      const size_t            out_distance)
try
{
    log_trace(__func__,
              "description",
              description,
              "in_array_type",
              in_array_type,
              "out_array_type",
              out_array_type,
              "in_offsets",
              std::make_pair(in_offsets, offset_count(in_array_type)),
              "out_offsets",
              std::make_pair(out_offsets, offset_count(out_array_type)),
              "in_strides",
              std::make_pair(in_strides, in_strides_size),
              "in_distance",
              in_distance,
              "out_strides",
              std::make_pair(out_strides, out_strides_size),
              "out_distance",
              out_distance);

    for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
    {
        // object's I/O members to (re)set
        auto& desc_io_offsets
            = io == io_data_label::INPUT ? description->inOffset : description->outOffset;
        auto& desc_io_layout
            = io == io_data_label::INPUT ? description->input_layout : description->output_layout;
        // user's setting
        const auto& user_io_array_type
            = io == io_data_label::INPUT ? in_array_type : out_array_type;
        const auto& user_io_offsets = io == io_data_label::INPUT ? in_offsets : out_offsets;
        const auto& user_io_strides_sz
            = io == io_data_label::INPUT ? in_strides_size : out_strides_size;
        const auto& user_io_strides = io == io_data_label::INPUT ? in_strides : out_strides;
        const auto& user_io_dist    = io == io_data_label::INPUT ? in_distance : out_distance;
        // -------------------------------
        // Set/Reset description's members
        // -------------------------------
        // array type
        desc_io_layout.array_type = user_io_array_type;
        // offsets
        desc_io_offsets[0] = desc_io_offsets[1] = 0; // default if unspecified
        if(user_io_offsets != nullptr)
        {
            desc_io_offsets[0] = user_io_offsets[0];
            if(array_type_is_planar(user_io_array_type))
                desc_io_offsets[1] = user_io_offsets[1];
        }
        // layout parameters: implicit default strides (resp. distances) to be determined
        // at plan creation if strides are unspecified here (resp. distances are 0).
        // NB: clear() leaves the array type (and precision) untouched.
        desc_io_layout.clear();
        if(user_io_strides)
        {
            desc_io_layout.len_axes.resize(user_io_strides_sz);
            for(size_t dim = 0; dim < user_io_strides_sz; dim++)
                desc_io_layout.len_axes[dim].inbuffer_stride = user_io_strides[dim];
        }
        if(user_io_dist != 0)
        {
            desc_io_layout.batch_axes.resize(1);
            desc_io_layout.batch_axes[0].inbuffer_stride = user_io_dist;
        }
    }
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_description_create(rocfft_plan_description* description)
try
{
    rocfft_plan_description desc = new rocfft_plan_description_t;
    *description                 = desc;
    log_trace(__func__, "description", *description);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_description_destroy(rocfft_plan_description description)
try
{
    log_trace(__func__, "description", description);
    if(description != nullptr)
    {
        delete description;
    }
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_field_create(rocfft_field* field)
try
{
    *field = new rocfft_field_t;
    log_trace(__func__, "field", *field);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_field_destroy(rocfft_field field)
try
{
    log_trace(__func__, "field", field);
    delete field;
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

std::string rocfft_brick_t::str() const
{
    return layout.str() + " " + location.str();
}

// internal brick-adding API
void rocfft_field_t::add_brick_internal(rocfft_field_t& field, const rocfft_brick_t& brick)
{
    if(!field.empty() && !brick.layout.is_dimensionally_consistent_with(field.get_brick(0).layout))
    {
        // could motivate a new "rocfft_status_invalid_brick{_dimensions}" error code
        throw std::runtime_error(
            "Brick to be added is not dimensionally consistent with other brick(s) in field.");
    }

    field.bricks.emplace_back(brick);
}

// public brick-adding API that logs
rocfft_status rocfft_field_add_brick(rocfft_field field, rocfft_brick brick)
try
{
    log_trace(__func__, "field", field, "brick", brick);
    if(!field || !brick)
        return rocfft_status_invalid_arg_value;
    rocfft_field_t::add_brick_internal(*field, *brick);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

// public brick-creating API that logs calls
rocfft_status rocfft_brick_create(rocfft_brick* brick,
                                  const size_t* field_lower,
                                  const size_t* field_upper,
                                  const size_t* brick_stride,
                                  size_t        dim,
                                  int           deviceID)
try
{
    log_trace(__func__,
              "brick",
              brick,
              "field_lower",
              std::make_pair(field_lower, dim),
              "field_upper",
              std::make_pair(field_upper, dim),
              "brick_stride",
              std::make_pair(brick_stride, dim),
              "dim",
              dim,
              "deviceID",
              deviceID);
    if(!brick)
        return rocfft_status_invalid_arg_value;

    if(dim < 2 || dim > 4) // {1,2,3} length dimensions + 1 batch dimension
        return rocfft_status_invalid_dimensions;

    if(!field_lower || !field_upper || !brick_stride)
        return rocfft_status_invalid_arg_value;

    // Assume comm rank 0, as we don't have a communicator at
    // this point.  If this is actually an MPI transform, these
    // bricks will be recreated with correct rank when we gather all
    // of the brick data at plan creation time.
    auto brick_ptr
        = std::make_unique<rocfft_brick_t>(std::vector<size_t>{field_lower, field_lower + dim},
                                           std::vector<size_t>{field_upper, field_upper + dim},
                                           std::vector<size_t>{brick_stride, brick_stride + dim},
                                           rocfft_location_t{0, deviceID});
    *brick = brick_ptr.release();
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_brick_destroy(rocfft_brick brick)
try
{
    log_trace(__func__, "brick", brick);
    delete brick;
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_description_add_infield(rocfft_plan_description description,
                                                  rocfft_field            field)
try
{
    log_trace(__func__, "description", description, "field", field);
    if(!description || !field)
        return rocfft_status_invalid_arg_value;
    description->inFields.push_back(*field);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_description_add_outfield(rocfft_plan_description description,
                                                   rocfft_field            field)
try
{
    log_trace(__func__, "description", description, "field", field);
    if(!description || !field)
        return rocfft_status_invalid_arg_value;
    description->outFields.push_back(*field);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_description_set_load_callback(rocfft_plan_description description,
                                                        const char*             symbol_name,
                                                        const void*             bitcode_data,
                                                        size_t                  bitcode_len_bytes,
                                                        size_t                  shared_mem_bytes)
try
{
    log_trace(__func__,
              "description",
              description,
              "symbol_name",
              symbol_name,
              "bitcode_data",
              bitcode_data,
              "bitcode_len_bytes",
              bitcode_len_bytes,
              "shared_mem_bytes",
              shared_mem_bytes);
    if(!description)
        return rocfft_status_invalid_arg_value;

    // shared memory for callbacks is not currently supported
    if(shared_mem_bytes)
        return rocfft_status_invalid_arg_value;

    description->loadOps.spirv_cb.set(symbol_name, bitcode_data, bitcode_len_bytes);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_description_set_store_callback(rocfft_plan_description description,
                                                         const char*             symbol_name,
                                                         const void*             bitcode_data,
                                                         size_t                  bitcode_len_bytes,
                                                         size_t                  shared_mem_bytes)
try
{
    log_trace(__func__,
              "description",
              description,
              "symbol_name",
              symbol_name,
              "bitcode_data",
              bitcode_data,
              "bitcode_len_bytes",
              bitcode_len_bytes,
              "shared_mem_bytes",
              shared_mem_bytes);
    if(!description)
        return rocfft_status_invalid_arg_value;

    // shared memory for callbacks is not currently supported
    if(shared_mem_bytes)
        return rocfft_status_invalid_arg_value;

    description->storeOps.spirv_cb.set(symbol_name, bitcode_data, bitcode_len_bytes);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

std::vector<size_t> rocfft_plan_t::get_user_facing_lengths() const
{
    if(transformType == rocfft_transform_type_complex_forward
       || transformType == rocfft_transform_type_real_forward)
    {
        return desc.input_layout.lengths();
    }
    return desc.output_layout.lengths();
}

std::string rocfft_bench_command(const rocfft_plan& plan)
{
    rocfft_params params;

    params.nbatch         = plan->desc.batch();
    params.placement      = fft_result_placement_from_rocfft_result_placement(plan->placement);
    params.transform_type = fft_transform_type_from_rocfft_transform_type(plan->transformType);
    params.precision      = fft_precision_from_rocfft_precision(plan->precision);
    params.itype = fft_array_type_from_rocfft_array_type(plan->desc.input_layout.get_array_type());
    params.otype = fft_array_type_from_rocfft_array_type(plan->desc.output_layout.get_array_type());
    params.idist = plan->desc.input_layout.distance();
    params.odist = plan->desc.output_layout.distance();
    params.scale_factor = plan->desc.storeOps.scale_factor;

    // reverse-copy lengths and strides (col-major to row-major)
    const auto lengths  = plan->get_user_facing_lengths();
    const auto istrides = plan->desc.input_layout.strides();
    const auto ostrides = plan->desc.output_layout.strides();
    params.length.assign(lengths.rbegin(), lengths.rend());
    params.istride.assign(istrides.rbegin(), istrides.rend());
    params.ostride.assign(ostrides.rbegin(), ostrides.rend());
    // copy offsets
    params.ioffset.assign(plan->desc.inOffset.begin(), plan->desc.inOffset.end());
    params.ooffset.assign(plan->desc.outOffset.begin(), plan->desc.outOffset.end());
    // fields:
    auto copy_fields_to_params
        = [&](std::vector<fft_params::fft_field>& dest, const std::vector<rocfft_field_t>& src) {
              dest.resize(src.size());
              for(size_t fidx = 0; fidx < src.size(); ++fidx)
              {
                  dest[fidx].bricks.resize(src[fidx].num_bricks());
                  for(size_t bidx = 0; bidx < src[fidx].num_bricks(); ++bidx)
                  {
                      fft_params::fft_brick& dest_brick = dest[fidx].bricks[bidx];
                      const rocfft_brick_t&  src_brick  = src[fidx].get_brick(bidx);
                      // reverse-copy bricks' coordinates and strides (col-major to row-major)
                      const auto& src_layout = src_brick.layout;
                      const auto  lower_cm   = src_layout.lower();
                      const auto  upper_cm   = src_layout.upper();
                      const auto  strides_cm = src_layout.strides_and_distances();
                      dest_brick.lower.assign(lower_cm.rbegin(), lower_cm.rend());
                      dest_brick.upper.assign(upper_cm.rbegin(), upper_cm.rend());
                      dest_brick.stride.assign(strides_cm.rbegin(), strides_cm.rend());
                      dest_brick.rank   = src_brick.location.comm_rank;
                      dest_brick.device = src_brick.location.device;
                  }
              }
          };
    copy_fields_to_params(params.ifields, plan->desc.inFields);
    copy_fields_to_params(params.ofields, plan->desc.outFields);

    std::stringstream bench;
    bench << "rocfft-bench --token ";
    bench << params.token();

    return bench.str();
}

rocfft_location_t rocfft_plan_description_t::get_current_location() const
{
    rocfft_location_t current_loc;
    current_loc.comm_rank = get_local_comm_rank();
    current_loc.device    = hipInvalidDeviceId;
    if(hipGetDevice(&current_loc.device) != hipSuccess || current_loc.device == hipInvalidDeviceId)
        throw std::runtime_error("hipGetDevice failed");
    return current_loc;
}

NodeMetaData
    rocfft_plan_t::get_single_dev_exec_plan_metadata(const rocfft_location_t& exec_plan_location)
{
    NodeMetaData root_plan(nullptr);
    root_plan.dimension         = desc.rank();
    root_plan.batch             = desc.batch();
    root_plan.precision         = precision;
    root_plan.direction         = ((transformType == rocfft_transform_type_complex_forward)
                           || (transformType == rocfft_transform_type_real_forward))
                                      ? -1
                                      : 1;
    root_plan.inArrayType       = desc.input_layout.get_array_type();
    root_plan.outArrayType      = desc.output_layout.get_array_type();
    root_plan.rootTransformType = transformType;
    // root plan's data layouts and placement may be different than the calling plan's
    std::optional<data_set_t> root_plan_input_layout, root_plan_output_layout;
    if(desc.has_undistributed_io_on_current_location()
       && desc.get_current_location() == exec_plan_location)
    {
        // "true" single-device usage (no I/O field used or glorified version using
        // lone bricks for some reason): use the calling plan's own parameters
        root_plan_input_layout  = desc.undistributed_layout_for(io_data_label::INPUT);
        root_plan_output_layout = desc.undistributed_layout_for(io_data_label::OUTPUT);
        root_plan.placement     = placement;
        root_plan.input_buffer  = BufferPtr::user_input(0, desc.get_local_comm_rank());
        if(root_plan.placement == rocfft_placement_inplace)
            root_plan.output_buffer = root_plan.input_buffer;
        else
            root_plan.output_buffer = BufferPtr::user_output(0, desc.get_local_comm_rank());
    }
    else
    {
        // Single-device plan can always operate out-of-place, but that may trigger
        // undesirable additional costs such as extra temporary buffer required for
        // output results (and/or unfriendly gather/scatter extra steps in case of
        // real transforms). If possible (and allowed) or likely preferable,
        // in-place operations are used instead.
        for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
        {
            auto& root_plan_io_buffer
                = io == io_data_label::INPUT ? root_plan.input_buffer : root_plan.output_buffer;
            auto& root_plan_io_layout
                = io == io_data_label::INPUT ? root_plan_input_layout : root_plan_output_layout;
            if(root_plan_io_layout)
                continue; // layout already set
            const auto io_loc = desc.expected_undistributed_location_for(io);
            if(io_loc && *io_loc == exec_plan_location)
            {
                // The execution plan can access the user's undistributed data directly
                // (output buffers are ignored for in-place plans: output data lives in
                // input buffers)
                root_plan_io_buffer
                    = io == io_data_label::INPUT || placement == rocfft_placement_inplace
                          ? BufferPtr::user_input(0, desc.get_local_comm_rank())
                          : BufferPtr::user_output(0, desc.get_local_comm_rank());
                root_plan_io_layout = desc.undistributed_layout_for(io);
                // other io layout to be set for the execution plan:
                auto& root_plan_other_io_layout = other(io) == io_data_label::INPUT
                                                      ? root_plan_input_layout
                                                      : root_plan_output_layout;
                auto& root_plan_other_io_buffer = other(io) == io_data_label::INPUT
                                                      ? root_plan.input_buffer
                                                      : root_plan.output_buffer;
                auto  tmp = root_plan_io_layout->get_other_inplace_data_set_for(
                    other(io), transformType, desc.innermost_length_is_odd(other(io)));
                // If tmp has a value set, in-place operations can be done using that layout
                // - if the plan was configured in-place by the user
                // - or if the execution plan can operate entirely in the user's (undistributed)
                //   output data buffer without risking overwriting anything it shouldn't touch
                //   (i.e., if contiguous data is expected therein), *and* without risking writing
                //   past the buffer's bounds.
                if(tmp
                   && (placement == rocfft_placement_inplace
                       || (io == io_data_label::OUTPUT && root_plan_io_layout->is_contiguous()
                           && transformType != rocfft_transform_type_real_inverse)))
                {
                    // execution plan may and can operate in-place.
                    root_plan_other_io_layout = std::move(*tmp);
                    root_plan.placement       = rocfft_placement_inplace;
                    root_plan_other_io_buffer = root_plan_io_buffer;
                }
                else
                {
                    // in-place is not allowed or it can't be done or it would require a larger buffer
                    // than what's safe to expect from user. Pack results contiguously in a temporary
                    // buffer and work out of place.
                    const auto& other_io_layout = other(io) == io_data_label::INPUT
                                                      ? desc.input_layout
                                                      : desc.output_layout;
                    root_plan_other_io_layout   = other_io_layout.get_packed_data_set();
                    root_plan.placement         = rocfft_placement_notinplace;
                    const auto tmp_size         = root_plan_other_io_layout->buffer_size_bytes();
                    root_plan_other_io_buffer
                        = tempBuffers.emplace(desc.get_current_location(), tmp_size);
                }
            }
        }
    }

    if(!root_plan_input_layout && !root_plan_output_layout)
    {
        // Input and output data are distributed or none of them are directly accessible
        // from the current location. Temporary buffers on current device are used for input
        // and output of the execution plan. In-place default layout operations are
        // used to minimize the library's memory footprint.
        root_plan.placement    = rocfft_placement_inplace;
        root_plan_input_layout = desc.input_layout.get_packed_data_set(
            transformType == rocfft_transform_type_real_forward);
        root_plan_output_layout = desc.output_layout.get_packed_data_set(
            transformType == rocfft_transform_type_real_inverse);

        const auto tmp_size    = std::max(root_plan_input_layout->buffer_size_bytes(),
                                       root_plan_output_layout->buffer_size_bytes());
        root_plan.input_buffer = root_plan.output_buffer
            = tempBuffers.emplace(desc.get_current_location(), tmp_size);
    }
    // I/O should both be fully defined at this point
    for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
    {
        const auto& io_is_defined = io == io_data_label::INPUT
                                        ? (root_plan_input_layout && root_plan.input_buffer)
                                        : (root_plan_output_layout && root_plan.output_buffer);
        if(!io_is_defined)
            throw std::logic_error(ROCFFT_CURRENT_FUNCTION + " failed to define the " + to_str(io)
                                   + " layout and/or the corresponding buffer for the "
                                     "single-device execution plan item");
    }

    root_plan.length       = root_plan_input_layout->lengths();
    root_plan.inStride     = root_plan_input_layout->strides();
    root_plan.iDist        = root_plan_input_layout->distance();
    root_plan.outputLength = root_plan_output_layout->lengths();
    root_plan.outStride    = root_plan_output_layout->strides();
    root_plan.oDist        = root_plan_output_layout->distance();

    root_plan.deviceProp = get_curr_device_prop();

    return root_plan;
}

// return an ExecPlan that transposes a brick
static std::unique_ptr<ExecPlan> transpose_brick(int                        local_comm_rank,
                                                 rocfft_location_t          location,
                                                 const std::vector<size_t>& length,
                                                 rocfft_precision           precision,
                                                 rocfft_array_type          arrayType,
                                                 BufferPtr                  inputPtr,
                                                 size_t                     offsetIn,
                                                 const std::vector<size_t>& strideIn,
                                                 BufferPtr                  outputPtr,
                                                 size_t                     offsetOut,
                                                 const std::vector<size_t>& strideOut,
                                                 std::string&&              description,
                                                 std::optional<LoadOps>     loadOps  = std::nullopt,
                                                 std::optional<StoreOps>    storeOps = std::nullopt)
{
    auto      execPlanMultiItem = std::make_unique<ExecPlan>(local_comm_rank, true, location);
    ExecPlan& execPlan          = *execPlanMultiItem;
    execPlan.deviceProp         = get_curr_device_prop();

    // add input buffers provided by users
    execPlan.inputPtr  = inputPtr;
    execPlan.outputPtr = outputPtr;

    // transpose 2D
    switch(length.size())
    {
    case 2:
    {
        execPlan.rootPlan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE, nullptr);

        execPlan.rootPlan->length    = length;
        execPlan.rootPlan->dimension = 2;

        execPlan.rootPlan->outStride = strideOut;
        break;
    }
    case 3:
    {
        execPlan.rootPlan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE_XY_Z, nullptr);

        execPlan.rootPlan->length    = length;
        execPlan.rootPlan->dimension = 3;

        execPlan.rootPlan->outStride = strideOut;
        break;
    }
        // 4D is required if we have a 3D problem + batch
    case 4:
    {
        execPlan.rootPlan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE_XY_Z, nullptr);

        execPlan.rootPlan->length    = length;
        execPlan.rootPlan->dimension = 4;

        execPlan.rootPlan->outStride = strideOut;
        break;
    }
    default:
        throw std::runtime_error("unsupported transpose_brick dimension");
    }

    execPlan.rootPlan->loadOps  = std::move(loadOps);
    execPlan.rootPlan->storeOps = std::move(storeOps);

    // Set input/output buffers - these will either be actual user
    // input/output (when packing/unpacking for communication), or we
    // want the kernel to use overridden pointers that we allocate
    // during plan creation, which are also passed to look like user
    // input/output pointers.
    execPlan.rootPlan->obIn  = OB_USER_IN;
    execPlan.rootPlan->obOut = OB_USER_OUT;

    execPlan.oLength            = execPlan.rootPlan->length;
    execPlan.rootPlan->inStride = strideIn;

    execPlan.rootPlan->precision = precision;
    execPlan.rootPlan->placement = rocfft_placement_notinplace;
    execPlan.rootPlan->iOffset   = offsetIn;
    execPlan.rootPlan->oOffset   = offsetOut;

    execPlan.rootPlan->inArrayType  = arrayType;
    execPlan.rootPlan->outArrayType = arrayType;

    execPlan.execSeq.push_back(execPlan.rootPlan.get());

    // only initialize the execPlan with kernels, twiddles, etcn if it
    // will run on this rank
    if(local_comm_rank != location.comm_rank)
        return execPlanMultiItem;

    rocfft_scoped_device dev(location.device);
    execPlan.rootPlan->CreateDevKernelArgs();

    execPlan.rootPlan->comments.emplace_back(std::move(description));

    // TODO: on multi-rank plans, we should only compile for the current rank
    RuntimeCompilePlan(execPlan);

    // grid params are set during runtime compilation, put them on
    // the execPlan so they're known at exec time
    auto& gp       = execPlan.gridParam.emplace_back();
    dim3  gridDim  = execPlan.execSeq.front()->compiledKernel.get()->gridDim;
    dim3  blockDim = execPlan.execSeq.front()->compiledKernel.get()->blockDim;
    gp.b_x         = gridDim.x;
    gp.b_y         = gridDim.y;
    gp.b_z         = gridDim.z;
    gp.wgs_x       = blockDim.x;
    gp.wgs_y       = blockDim.y;
    gp.wgs_z       = blockDim.z;

    return execPlanMultiItem;
}

size_t rocfft_plan_description_t::rank() const
{
    const auto ret = input_layout.get_len_rank();
    if(ret != output_layout.get_len_rank())
        throw std::logic_error("Inconsistent ranks between input and output layouts detected by "
                               + ROCFFT_CURRENT_FUNCTION);

    return ret;
}

size_t rocfft_plan_description_t::batch() const
{
    if(input_layout.get_batch_rank() != 1 || output_layout.get_batch_rank() != 1)
        throw std::logic_error(
            "Unexpected number of batch dimensions detected in input or output layout by "
            + ROCFFT_CURRENT_FUNCTION);
    const auto ret = input_layout.batch();
    if(ret != output_layout.batch())
        throw std::logic_error(
            "Inconsistent batch values between input and output layouts detected by "
            + ROCFFT_CURRENT_FUNCTION);

    return ret;
}

rocfft_field_t::rocfft_field_t(std::vector<rocfft_brick_t> field_bricks)
    : bricks(std::move(field_bricks))
{
    if(bricks.empty())
    {
        throw std::invalid_argument(ROCFFT_CURRENT_FUNCTION + " cannot operate on empty fields.");
    }
    // compute field's global range: set global lengths and batch for the field based
    // on the bricks's supremum
    const auto          len_rank   = bricks[0].layout.get_len_rank();
    const auto          batch_rank = bricks[0].layout.get_batch_rank();
    std::vector<size_t> global_lengths(len_rank);
    std::vector<size_t> global_batches(batch_rank);
    for(const auto& brick : bricks)
    {
        if(brick.layout.get_len_rank() != len_rank || brick.layout.get_batch_rank() != batch_rank)
        {
            throw std::invalid_argument(ROCFFT_CURRENT_FUNCTION
                                        + " requires dimensionally-consistent bricks");
        }
        const auto brick_upper = brick.layout.upper();
        for(size_t idx = 0; idx < brick_upper.size(); idx++)
        {
            if(idx < len_rank)
                global_lengths[idx] = std::max(global_lengths[idx], brick_upper[idx]);
            else
                global_batches[idx - len_rank]
                    = std::max(global_batches[idx - len_rank], brick_upper[idx]);
        }
    }
    // note: strides are irrelevant for the global data range.
    // Default contiguous strides are used here for simplicity.
    global_data_range = data_set_t::default_full_range(global_lengths, global_batches);

    // verify consistency and validity of the bricks as a field tessellation
    if(!has_valid_tessellation())
    {
        throw std::invalid_argument(ROCFFT_CURRENT_FUNCTION
                                    + " detected an invalid list of bricks (incomplete or "
                                      "overlapping coverage of the field's global data range)");
    }
    for(size_t dim = 0; dim < global_data_range.get_len_rank(); dim++)
    {
        if(std::all_of(bricks.begin(), bricks.end(), [&dim, this](const rocfft_brick_t& b) {
               return b.layout[dim].has_same_logical_range_as(global_data_range[dim]);
           }))
        {
            undistributed_length_dimensions.insert(dim);
        }
    }

    // make sure bricks are sorted by increasing ranks (without modifying
    // brick ordering within ranks)
    std::stable_sort(
        bricks.begin(), bricks.end(), [](const rocfft_brick_t& a, const rocfft_brick_t& b) {
            return a.location.comm_rank < b.location.comm_rank;
        });
}

bool rocfft_field_t::has_valid_tessellation() const
{
    size_t total_brick_logical_count = 0;
    for(auto brickI = bricks.begin(); brickI != bricks.end(); ++brickI)
    {
        for(auto brickJ = brickI + 1; brickJ != bricks.end(); ++brickJ)
        {
            const auto ij_intersection
                = data_set_t::make_contiguous_intersection_of(brickI->layout, brickJ->layout);
            if(!ij_intersection.is_empty())
                return false;
        }
        // Add up the brick's logical count
        total_brick_logical_count += brickI->layout.logical_count();
    }

    // The bricks cover the whole index space iff their total number of
    // logical elements is the same as the full data layout
    return global_data_range.logical_count() == total_brick_logical_count;
}

void rocfft_field_t::erase_unit_length_axis(size_t len_dim)
{
    if(len_dim >= global_data_range.get_len_rank())
        throw std::out_of_range(ROCFFT_CURRENT_FUNCTION
                                + " cannot erase a length dimension that is out of bounds");
    if(global_data_range[len_dim].logical_span() != 1)
        throw std::invalid_argument(ROCFFT_CURRENT_FUNCTION
                                    + " cannot erase a length dimension that is not of length 1");
    if(!undistributed_length_dimensions.contains(len_dim))
        throw std::invalid_argument(ROCFFT_CURRENT_FUNCTION
                                    + " cannot erase a length dimension that is distributed");

    for(auto& brick : bricks)
    {
        brick.layout.len_axes.erase(brick.layout.len_axes.begin() + len_dim);
    }
    global_data_range.len_axes.erase(global_data_range.len_axes.begin() + len_dim);
    std::set<size_t> new_undistributed_length_dimensions;
    for(auto& dim : undistributed_length_dimensions)
    {
        if(dim < len_dim)
            new_undistributed_length_dimensions.insert(dim);
        else if(dim > len_dim)
            new_undistributed_length_dimensions.insert(dim - 1);
    }
    std::swap(undistributed_length_dimensions, new_undistributed_length_dimensions);
}

void rocfft_field_t::reorder_length_axes(const std::vector<size_t>& new_order)
{
    std::vector<size_t> current_order(global_data_range.get_len_rank());
    std::iota(current_order.begin(), current_order.end(), 0);
    if(!std::is_permutation(
           new_order.begin(), new_order.end(), current_order.begin(), current_order.end()))
    {
        throw std::invalid_argument("Invalid re-ordering of length axes requested to "
                                    + ROCFFT_CURRENT_FUNCTION);
    }
    // re-order lengths as requested across all members
    for(auto& brick : bricks)
    {
        brick.layout.reorder_length_axes(new_order);
    }
    global_data_range.reorder_length_axes(new_order);
    std::set<size_t> new_undistributed_length_dimensions;
    for(auto len_dim : undistributed_length_dimensions)
    {
        auto new_len_dim = std::distance(new_order.begin(),
                                         std::find(new_order.begin(), new_order.end(), len_dim));
        new_undistributed_length_dimensions.insert(new_len_dim);
    }
    std::swap(undistributed_length_dimensions, new_undistributed_length_dimensions);
}

rocfft_status
    rocfft_plan_description_t::finalize_and_validate_for(rocfft_transform_type   dft_type,
                                                         rocfft_result_placement placement,
                                                         rocfft_precision        precision,
                                                         const size_t*           user_lengths,
                                                         const size_t            len_rank,
                                                         const size_t number_of_transforms)
{
    // -------------------------------------
    //   Finalize and validate I/O layouts
    // -------------------------------------
    for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
    {
        const bool is_real_domain
            = (dft_type == rocfft_transform_type_real_forward && io == io_data_label::INPUT)
              || (dft_type == rocfft_transform_type_real_inverse && io == io_data_label::OUTPUT);
        const bool is_hermitian_domain
            = (dft_type == rocfft_transform_type_real_forward && io == io_data_label::OUTPUT)
              || (dft_type == rocfft_transform_type_real_inverse && io == io_data_label::INPUT);
        // Finalize the I/O layouts with the user-provided lengths
        auto&               io_layout = io == io_data_label::INPUT ? input_layout : output_layout;
        std::vector<size_t> io_lengths(user_lengths, user_lengths + len_rank);
        if(is_hermitian_domain)
            io_lengths[0] = user_lengths[0] / 2 + 1;
        else
            io_lengths[0] = user_lengths[0];
        const auto current_strides = io_layout.strides();
        // Current strides may be empty (if unset by user for implicit default)
        // If not, users must have set len_rank of them
        if(!current_strides.empty() && current_strides.size() != len_rank)
        {
            return rocfft_status_invalid_strides;
        }
        const auto current_distances = io_layout.distances();
        // Current distances may be empty (if 0-initialized by the user for implicit default)
        // If not, users cannot possibly have set more than 1 (multi-dimensional batches not
        // exposed to users)
        if(!current_distances.empty() && current_distances.size() != 1)
        {
            // cannot happen, theoretically
            throw std::logic_error(ROCFFT_CURRENT_FUNCTION
                                   + " detected an unexpected batch rank in a plan description");
        }
        io_layout.full_range_reset(io_lengths,
                                   current_strides /* default strides set if empty */,
                                   {number_of_transforms},
                                   current_distances /* default distances if empty */,
                                   is_real_domain && placement == rocfft_placement_inplace);
        io_layout.set_precision(precision);
    }
    // -------------------------------------------
    //   Finalize and validate I/O fields if any
    // -------------------------------------------
#ifdef ROCFFT_MPI_ENABLE
    const auto rc_mpi = allgather_brick_params_mpi();
    if(rc_mpi != rocfft_status_success)
        return rc_mpi;
#endif
    for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
    {
        const auto& expected_full_range = io == io_data_label::INPUT ? input_layout : output_layout;
        auto&       io_fields           = io == io_data_label::INPUT ? inFields : outFields;
        // Re-construct fields via the validating constructor (bricks were added
        // incrementally by the public C API without validation)
        std::for_each(
            io_fields.begin(), io_fields.end(), [](auto& io_field) { io_field.finalize(); });
        if(std::any_of(
               io_fields.begin(), io_fields.end(), [&expected_full_range](const auto& io_field) {
                   return !expected_full_range.is_dimensionally_consistent_with(
                              io_field.get_global_data_range())
                          || !expected_full_range.has_same_logical_range_as(
                              io_field.get_global_data_range());
               }))
        {
            // This would warrant a dedicated error code. For now, throw an std::runtime_error so
            // that ROCFFT_LAYER reports something insightful
            throw std::runtime_error("Inconsistent full data range detected for an " + to_str(io)
                                     + " field");
        }
        if(io_fields.empty())
        {
            if(comm_type != rocfft_comm_none)
            {
                // This would warrant a dedicated error code. For now, throw an std::runtime_error so
                // that ROCFFT_LAYER reports something insightful
                throw std::runtime_error("Multi-process transforms require both input and output "
                                         "fields to be specified");
            }
            else
            {
                // Single-proc: users may not set a field with a single brick in case of
                // undistributed input/output data. Internally, it may be convenient to
                // assimilate such usage to a lone-brick field usage: the internally-created
                // single_dev_ifield and/or single_dev_ofield serve that purpose.
                auto& single_dev_io_field
                    = io == io_data_label::INPUT ? single_dev_ifield : single_dev_ofield;
                // Like user-defined bricks, this brick does not carry the array type nor the
                // precision of expected_full_range (bricks get those in AIFFT-563).
                // expected_full_range has no embedding (cleared by full_range_reset).
                std::vector<rocfft_brick_t> single_dev_io_field_bricks(
                    1,
                    {data_set_t(expected_full_range.lower(),
                                expected_full_range.upper(),
                                expected_full_range.strides_and_distances(),
                                expected_full_range.get_batch_rank()),
                     get_current_location()});
                single_dev_io_field
                    = std::make_optional<rocfft_field_t>(std::move(single_dev_io_field_bricks));
            }
        }
    }

    if(inFields.size() > 1 || outFields.size() > 1)
    {
        // This would warrant a dedicated error code, e.g., rocfft_status_unsupported. For now,
        // throw an std::runtime_error so that ROCFFT_LAYER reports something insightful
        throw std::runtime_error("Multi-field transforms are not supported yet");
    }

    // -------------------------------------------------------------------------------
    // Remove trivial axes of unit lengths from layouts (and from all bricks' layouts,
    // too) and sort length axes by increasing strides (in corresponding bricks, too)
    // if that can be done consistently across ALL (full AND partial) data layouts at
    // play.
    // -------------------------------------------------------------------------------

    if(rank() > 1)
    {
        auto may_erase_length_dimension = [this](size_t len_dim, io_data_label io) -> bool {
            const auto& io_full_layout = io == io_data_label::INPUT ? input_layout : output_layout;
            const auto& io_fields      = io == io_data_label::INPUT ? inFields : outFields;
            return len_dim < io_full_layout.get_len_rank()
                   && io_full_layout[len_dim].logical_span() == 1
                   && std::all_of(
                       io_fields.begin(), io_fields.end(), [&len_dim](const rocfft_field_t& field) {
                           return field.get_undistributed_length_dimensions().contains(len_dim);
                       });
        };

        const bool is_real_dft = dft_is_real(dft_type);
        size_t     len_dim     = rank();
        while(len_dim-- > 0 && 1 < rank())
        {
            if(is_real_dft && len_dim == 0)
                break; // 0th length dimension must remain unchanged for real transforms
            if(may_erase_length_dimension(len_dim, io_data_label::INPUT)
               && may_erase_length_dimension(len_dim, io_data_label::OUTPUT))
            {
                for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
                {
                    auto& io_layout = io == io_data_label::INPUT ? input_layout : output_layout;
                    auto& io_fields = io == io_data_label::INPUT ? inFields : outFields;
                    io_layout.len_axes.erase(io_layout.len_axes.begin() + len_dim);
                    std::for_each(
                        io_fields.begin(), io_fields.end(), [&len_dim](rocfft_field_t& field) {
                            field.erase_unit_length_axis(len_dim);
                        });
                    // update internal helper relevant in case of I/O field unset by user
                    auto& single_dev_iofield
                        = io == io_data_label::INPUT ? single_dev_ifield : single_dev_ofield;
                    if(single_dev_iofield)
                        single_dev_iofield->erase_unit_length_axis(len_dim);
                }
                // no incrementing of len_dim
            }
        }
        if(rank() > (is_real_dft ? 2 : 1))
        {
            // Sort qualifying dimensions by increasing strides, if that can be done
            // consistently across all relevant layouts at play
            auto bricks_have_consistent_stride_ordering
                = [this, is_real_dft](io_data_label io) -> bool {
                const auto& io_full_layout
                    = io == io_data_label::INPUT ? input_layout : output_layout;
                const auto& io_fields = io == io_data_label::INPUT ? inFields : outFields;
                return std::all_of(
                    io_fields.begin(),
                    io_fields.end(),
                    [&io_full_layout, is_real_dft](const rocfft_field_t& field) {
                        return std::all_of(
                            field.get_bricks().begin(),
                            field.get_bricks().end(),
                            [&io_full_layout, is_real_dft](const auto& brick) {
                                return io_full_layout.length_axes_by_increasing_strides(is_real_dft)
                                       == brick.layout.length_axes_by_increasing_strides(
                                           is_real_dft);
                            });
                    });
            };

            if(input_layout.length_axes_by_increasing_strides(is_real_dft)
                   == output_layout.length_axes_by_increasing_strides(is_real_dft)
               && bricks_have_consistent_stride_ordering(io_data_label::INPUT)
               && bricks_have_consistent_stride_ordering(io_data_label::OUTPUT))
            {
                const auto new_len_order
                    = input_layout.length_axes_by_increasing_strides(is_real_dft);
                for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
                {
                    auto& io_layout = io == io_data_label::INPUT ? input_layout : output_layout;
                    auto& io_fields = io == io_data_label::INPUT ? inFields : outFields;
                    io_layout.reorder_length_axes(new_len_order);
                    std::for_each(io_fields.begin(),
                                  io_fields.end(),
                                  [&new_len_order](rocfft_field_t& field) {
                                      field.reorder_length_axes(new_len_order);
                                  });

                    // update internal helper relevant in case of I/O field unset by user
                    auto& single_dev_iofield
                        = io == io_data_label::INPUT ? single_dev_ifield : single_dev_ofield;
                    if(single_dev_iofield)
                        single_dev_iofield->reorder_length_axes(new_len_order);
                }
            }
        }
    }

    // -----------------------------------------
    //   Finalize and validate I/O array types
    // -----------------------------------------
    for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
    {
        auto& io_array_type
            = io == io_data_label::INPUT ? input_layout.array_type : output_layout.array_type;
        const bool is_real_domain
            = (dft_type == rocfft_transform_type_real_forward && io == io_data_label::INPUT)
              || (dft_type == rocfft_transform_type_real_inverse && io == io_data_label::OUTPUT);
        const bool is_hermitian_domain
            = (dft_type == rocfft_transform_type_real_forward && io == io_data_label::OUTPUT)
              || (dft_type == rocfft_transform_type_real_inverse && io == io_data_label::INPUT);

        if(io_array_type == rocfft_array_type_unset)
        {
            switch(dft_type)
            {
            case rocfft_transform_type_complex_forward:
            case rocfft_transform_type_complex_inverse:
                io_array_type = rocfft_array_type_complex_interleaved;
                break;
            case rocfft_transform_type_real_forward:
            case rocfft_transform_type_real_inverse:
                io_array_type = is_real_domain ? rocfft_array_type_real
                                               : rocfft_array_type_hermitian_interleaved;
                break;
            default:
                throw std::invalid_argument("Unexpected type of transform given to "
                                            + ROCFFT_CURRENT_FUNCTION);
            }
        }

        // planar array types only supported if no field is set (on input or output)
        if(array_type_is_planar(io_array_type) && (!inFields.empty() || !outFields.empty()))
            return rocfft_status_invalid_array_type;

        switch(dft_type)
        {
        case rocfft_transform_type_complex_forward:
        case rocfft_transform_type_complex_inverse:
            if(!array_type_is_complex_but_not_hermitian(io_array_type))
                return rocfft_status_invalid_array_type;
            break;
        case rocfft_transform_type_real_forward:
        case rocfft_transform_type_real_inverse:
            if((is_real_domain && !array_type_is_real(io_array_type))
               || (is_hermitian_domain && !array_type_is_hermitian(io_array_type)))
                return rocfft_status_invalid_array_type;
            break;
        default:
            throw std::invalid_argument("Unexpected type of transform given to "
                                        + ROCFFT_CURRENT_FUNCTION);
        }
    }

    // Non-zero offsets are not supported yet, actually.
    for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
    {
        const auto& io_fields = io == io_data_label::INPUT ? inFields : outFields;
        if(!io_fields.empty())
            continue; // offsets are ignored if fields are used
        const auto& io_offsets    = io == io_data_label::INPUT ? inOffset : outOffset;
        const auto  io_array_type = io == io_data_label::INPUT ? input_layout.get_array_type()
                                                               : output_layout.get_array_type();
        if(io_offsets[0] != 0 || (array_type_is_planar(io_array_type) && io_offsets[1] != 0))
        {
            if(LOG_PLAN_ENABLED())
                *LogSingleton::GetInstance().GetPlanOS()
                    << "Non-zero offsets are not supported yet" << std::endl;
            return rocfft_status_invalid_offset;
        }
    }

    // -----------------------------------------
    //        In-place specific validations
    // -----------------------------------------
    if(placement == rocfft_placement_inplace)
    {
        // ----------------------------------------------------
        //      Validate array types for in-place operations
        // ----------------------------------------------------
        switch(dft_type)
        {
        case rocfft_transform_type_complex_forward:
        case rocfft_transform_type_complex_inverse:
            // We need same array type for input and output
            if(input_layout.get_array_type() != output_layout.get_array_type())
                return rocfft_status_invalid_array_type;
            break;
        case rocfft_transform_type_real_forward:
        case rocfft_transform_type_real_inverse:
        {
            // Hermitian array must be interleaved
            const auto hermitian_array_type = dft_type == rocfft_transform_type_real_forward
                                                  ? output_layout.get_array_type()
                                                  : input_layout.get_array_type();
            if(!array_type_is_interleaved(hermitian_array_type))
                return rocfft_status_invalid_array_type;
        }
        break;
        default:
            throw std::invalid_argument("Unexpected type of transform given to "
                                        + ROCFFT_CURRENT_FUNCTION);
        }
        // ----------------------------------------------------------------------
        //   Consistency of data locations for multi-device in-place operations
        // ----------------------------------------------------------------------
        if(!inFields.empty() || !outFields.empty())
        {
            // Verify that input and output locations match
            if(inFields.empty() || outFields.empty())
            {
                const auto& first_corresponding_brick
                    = inFields.empty() ? outFields[0].get_brick(0) : inFields[0].get_brick(0);
                if(first_corresponding_brick.location != get_current_location())
                {
                    // This would warrant a dedicated error code, e.g.,
                    // "rocfft_status_invalid_description". For now, throw an std::runtime_error
                    // so that ROCFFT_LAYER reports something insightful
                    throw std::runtime_error(
                        "If only one field is used and in-place operations are required, the first "
                        "brick on the first field must be located on the current device");
                }
            }
            else
            {
                // Fields are used for both input and output, parse all bricks in
                // parallel and verify per-rank consistency of locations
                const auto local_rank = get_local_comm_rank();
                for(size_t field_idx = 0; field_idx < std::min(inFields.size(), outFields.size());
                    field_idx++)
                {
                    const auto local_ibricks
                        = std::equal_range(inFields[field_idx].get_bricks().begin(),
                                           inFields[field_idx].get_bricks().end(),
                                           local_rank,
                                           match_comm_rank());
                    const auto local_obricks
                        = std::equal_range(outFields[field_idx].get_bricks().begin(),
                                           outFields[field_idx].get_bricks().end(),
                                           local_rank,
                                           match_comm_rank());
                    auto ibrick = local_ibricks.first;
                    auto obrick = local_obricks.first;
                    while(ibrick != local_ibricks.second && obrick != local_obricks.second)
                    {
                        if(ibrick->location.device != obrick->location.device)
                        {
                            throw std::runtime_error(
                                "Inconsistent brick locations for in-place operations: input brick "
                                + ibrick->str() + " and output brick " + obrick->str()
                                + " were expected on the same device");
                        }
                        ibrick++;
                        obrick++;
                    }
                }
            }
        }
        // -------------------------------------------------------------------
        //          Consistency of data layouts for in-place operations
        // -------------------------------------------------------------------
        if(has_undistributed_io_on_current_location())
        {
            // Actual single-device usage (possibly with lone bricks, though).
            // Lone bricks' layouts take precedence, if used
            const auto& in_layout           = undistributed_layout_for(io_data_label::INPUT);
            const auto& out_layout          = undistributed_layout_for(io_data_label::OUTPUT);
            const auto  expected_out_layout = in_layout.get_other_inplace_data_set_for(
                io_data_label::OUTPUT, dft_type, innermost_length_is_odd(io_data_label::OUTPUT));
            if(!expected_out_layout)
                throw std::runtime_error(
                    "Undistributed input layout is incompatible with in-place operations.");
            // Compare axes only: a lone brick's layout does not carry the array type and
            // precision that description layouts carry (until AIFFT-563), and in-place
            // array type consistency is validated above.
            if(!expected_out_layout->has_same_axes_as(out_layout))
                throw std::runtime_error("Undistributed input and output layout are not compatible "
                                         "for single-device in-place transforms.");
            // Check offsets if they're not to be ignored
            if(inFields.empty() && outFields.empty())
            {
                if(dft_type == rocfft_transform_type_complex_forward
                   || dft_type == rocfft_transform_type_complex_inverse)
                {
                    if(inOffset[0] != outOffset[0]
                       || (array_type_is_planar(input_layout.get_array_type())
                           && inOffset[1] != outOffset[1]))
                        throw std::runtime_error("Identical offsets are required for single-device "
                                                 "in-place complex transforms.");
                }
                else
                {
                    const auto& real_offset
                        = dft_type == rocfft_transform_type_real_forward ? inOffset : outOffset;
                    const auto& hermitian_offset
                        = dft_type == rocfft_transform_type_real_forward ? outOffset : inOffset;
                    if(real_offset[0] != 2 * hermitian_offset[0])
                        throw std::runtime_error(
                            "Inconsistent offsets for single-device in-place real transforms.");
                }
            }
            else if((inFields.empty() && inOffset[0] != 0 && !outFields.empty())
                    || (outFields.empty() && outOffset[0] != 0 && !inFields.empty()))
            {
                // If input (resp. output) is a lone-brick field while output (resp. input) has
                // no field set, the input (resp. output) offset values will be ignored and nonzero
                // offset values on output (resp. input) cannot be accepted (note: planar array
                // types not supported if any I/O field is set)
                throw std::runtime_error("Nonzero input (resp. output) offset values cannot be "
                                         "used for in-place operations if the output (resp. input) "
                                         "layout is dictated by a lone-brick field.");
            }
        }
        //else
        //{
        //    // TBD
        //    // "in-place" operations with non-trivial fields used on both inputs and outputs, so
        //    // offsets are ignored since brick layouts take precedence in that case.
        //    // TODO: parse input and output fields' bricks: for any brick that covers a non-partial
        //    // (i.e., full) length dimension that may be processed in-place, the corresponding
        //    // layout's requirements must be satisfied.
        //    // More developments required in data_set_t for those purposes, e.g., sthg like
        //    // -----------------------------------------------------------------------------------------------
        //    // data_set_t data_set_t::extract_full_length_axes_for(rocfft_transform_type dft_type);
        //    // -----------------------------------------------------------------------------------------------
        //    // then continue if empty or query the returned object's get_other_inplace_data_set_for and throw if
        //    // the returned optional has no value...
        //    //
        //}
    }

    return rocfft_status_success;
}

// Given user-specified brick layout, return a vector of BufferPtrs
// that point to those bricks.  Assign comm_rank and rank-specific
// index on those BufferPtrs appropriately.  Constructor specifies
// whether user input or user output BufferPtrs are returned.
//
// For example, if the input brick layout says rank-0 has 2 bricks
// and rank-1 has 3, this will return 5 BufferPtrs:
//
// - rank-0 user input index 0
// - rank-0 user input index 1
// - rank-1 user input index 0
// - rank-1 user input index 1
// - rank-1 user input index 2
template <typename BufferPtrConstruct>
static std::vector<BufferPtr> GatherUserBuffers(BufferPtrConstruct                 ctor,
                                                const std::vector<rocfft_brick_t>& bricks)
{
    std::vector<BufferPtr> ret;

    auto rank_sorter = [](const rocfft_brick_t& a, const rocfft_brick_t& b) {
        return a.location.comm_rank < b.location.comm_rank;
    };

    // In a multi-process environment, we've gathered the bricks on
    // multiple ranks into the field.  Bricks from the same rank should
    // appear together in the field.  Assert that this is the case,
    // since the code below depends on it.
    if(!std::is_sorted(bricks.begin(), bricks.end(), rank_sorter))
    {
        throw std::runtime_error("bricks not sorted after gather");
    }

    // go over the range of bricks on each rank
    for(auto range = std::equal_range(
            bricks.begin(), bricks.end(), bricks.front().location.comm_rank, match_comm_rank());
        range.first != range.second;
        range = std::equal_range(
            range.second, bricks.end(), range.second->location.comm_rank, match_comm_rank()))
    {
        // track the index of the user-provided brick
        for(size_t userIdx = 0; range.first != range.second; ++range.first, ++userIdx)
        {
            ret.emplace_back(ctor(userIdx, range.first->location.comm_rank));
        }
        if(range.second == bricks.end())
            break;
    }
    return ret;
}

// test if the specified dimension is split up across separate bricks
// in the field
static bool DimensionSplitInField(size_t length, size_t dimIdx, const rocfft_field_t& field)
{
    for(const auto& b : field.get_bricks())
        if(b.layout.lengths_and_batches()[dimIdx] != length)
            return true;
    return false;
}

// SBCC tiles along the first non-transformed axis, not along the batch.
// Keep the user's logical layout until after probing the solution map.
static ComputeScheme PrepareInnerBatch1D(NodeMetaData& data, ComputeScheme defaultScheme)
{
    if(data.dimension != 1 || !dft_is_complex(data.rootTransformType)
       || !array_type_is_complex_but_not_hermitian(data.inArrayType)
       || !array_type_is_complex_but_not_hermitian(data.outArrayType))
        return CS_NONE;

    struct ExtraAxis
    {
        size_t len;
        size_t istride;
        size_t ostride;
    };
    const auto             rank = data.inStride.size();
    std::vector<ExtraAxis> extra;
    extra.reserve(rank);
    for(size_t i = 1; i < rank; ++i)
    {
        if(data.length[i] > 1)
            extra.push_back({data.length[i], data.inStride[i], data.outStride[i]});
    }
    if(data.batch > 1)
        extra.push_back({data.batch, data.iDist, data.oDist});
    if(extra.empty())
        return CS_NONE;

    // Collapse contiguous non-transform axes before measuring the inner extent
    // (for example, multi-device 3D slab bricks carry two separate batch axes).
    bool merged = true;
    while(merged)
    {
        merged = false;
        for(size_t i = 0; i < extra.size() && !merged; ++i)
        {
            for(size_t j = 0; j < extra.size(); ++j)
            {
                if(i == j)
                    continue;
                if(extra[j].istride == extra[i].istride * extra[i].len
                   && extra[j].ostride == extra[i].ostride * extra[i].len)
                {
                    extra[i].len *= extra[j].len;
                    extra.erase(extra.begin() + j);
                    merged = true;
                    break;
                }
            }
        }
    }

    size_t innerIdx    = extra.size();
    size_t innerStride = std::numeric_limits<size_t>::max();
    for(size_t i = 0; i < extra.size(); ++i)
    {
        if(extra[i].istride < data.inStride[0] && extra[i].istride < innerStride)
        {
            innerIdx    = i;
            innerStride = extra[i].istride;
        }
        if(extra[i].ostride < data.outStride[0] && extra[i].ostride < innerStride)
        {
            innerIdx    = i;
            innerStride = extra[i].ostride;
        }
    }
    if(innerIdx == extra.size())
        return CS_NONE;

    const auto innerLength = extra[innerIdx].len;
    // For small one-sided batches, keep row-contiguous accesses on that side.
    // The row kernel also wins for some wide length-192 layouts, where an
    // extent cutoff does not help.
    if(defaultScheme == CS_KERNEL_STOCKHAM
       && (data.length[0] == 192
           || (innerLength < 4096 && (data.inStride[0] == 1 || data.outStride[0] == 1))))
        return CS_NONE;

    const function_pool pool(data.deviceProp);
    auto                scheme = CS_KERNEL_STOCKHAM_BLOCK_CC;
    if(!pool.has_SBCC_kernel(data.length[0], data.precision))
    {
        // Repack only when a wide unit-stride inner axis makes the extra
        // transposes worthwhile over the ordinary row kernel.
        if(defaultScheme != CS_KERNEL_STOCKHAM || innerStride != 1 || innerLength < 4096
           || data.length[0] < 512)
            return CS_NONE;
        scheme = CS_1D_TRANSPOSE;
    }

    std::swap(extra[0], extra[innerIdx]);
    // The default large-1D scheme may have appended a factor after the real axes.
    data.length.resize(1);
    data.inStride.resize(1);
    data.outStride.resize(1);
    for(const auto& axis : extra)
    {
        data.length.push_back(axis.len);
        data.inStride.push_back(axis.istride);
        data.outStride.push_back(axis.ostride);
    }
    data.batch = 1;
    if(!data.outputLength.empty())
        data.outputLength = data.length;
    data.iDist = compute_ptrdiff(data.length, data.inStride);
    data.oDist = compute_ptrdiff(data.length, data.outStride);
    return scheme;
}

// Construct a single-device execPlan - fill out the provided
// execPlan with nodes to implement the FFT.
template <bool probe_solution_map>
std::unique_ptr<ExecPlan>
    rocfft_plan_t::BuildSingleDevicePlan(NodeMetaData&                  rootPlanData,
                                         rocfft_location_t              location,
                                         const std::optional<LoadOps>&  loadOps,
                                         const std::optional<StoreOps>& storeOps,
                                         bool                           partOfMultiPlan)
{
    const auto local_comm_rank = desc.get_local_comm_rank();

    rocfft_scoped_device dev(location.device);

    auto execPlanMultiItem = std::make_unique<ExecPlan>(local_comm_rank, partOfMultiPlan, location);
    ExecPlan& execPlan     = *execPlanMultiItem;
    try
    {
        execPlan.deviceProp = rootPlanData.deviceProp;
        execPlan.rootPlan   = NodeFactory::CreateExplicitNode(rootPlanData, nullptr);

        // If we are doing tuning initializing now, we shouldn't apply any solution,
        // since we are trying enumerating solutions now
        if constexpr(probe_solution_map)
        {
            if(TuningBenchmarker::GetSingleton().IsInitializingTuning() == false)
            {
                execPlan.rootScheme = ApplySolution(execPlan);
                if(execPlan.rootScheme)
                {
                    execPlan.rootPlan = nullptr;
                    execPlan.rootPlan = NodeFactory::CreateExplicitNode(
                        rootPlanData, nullptr, execPlan.rootScheme->curScheme);
                }
            }
        }

        auto& tuning = TuningBenchmarker::GetSingleton();
        if(!execPlan.rootScheme && !tuning.IsInitializingTuning() && !tuning.IsProcessingTuning())
        {
            const auto scheme = PrepareInnerBatch1D(rootPlanData, execPlan.rootPlan->scheme);
            if(scheme != CS_NONE)
                execPlan.rootPlan = NodeFactory::CreateExplicitNode(rootPlanData, nullptr, scheme);
        }

        execPlan.iLength = rootPlanData.length;
        execPlan.oLength
            = rootPlanData.outputLength.empty() ? rootPlanData.length : rootPlanData.outputLength;

        // setup isUnitStride values
        execPlan.rootPlan->inStrideUnit  = BufferIsUnitStride(execPlan, OB_USER_IN);
        execPlan.rootPlan->outStrideUnit = BufferIsUnitStride(execPlan, OB_USER_OUT);

        // set load/store ops on the root plan
        if(loadOps)
            execPlan.rootPlan->loadOps = loadOps;
        if(storeOps)
            execPlan.rootPlan->storeOps = storeOps;
        execPlan.inputPtr  = rootPlanData.input_buffer;
        execPlan.outputPtr = rootPlanData.output_buffer;

        // only allocate kernels, twiddles, etc if plan will run on this rank
        if(local_comm_rank != location.comm_rank)
            return execPlanMultiItem;

        // check if we are doing tuning init now. If yes, we just return
        // since we are not going to do the execution
        if(TuningBenchmarker::GetSingleton().IsInitializingTuning())
        {
            EnumerateTrees(execPlan);
            TuningBenchmarker::GetSingleton().GetPacket()->init_step = false;
            TuningBenchmarker::GetSingleton().GetPacket()->is_tuning = true;
            return execPlanMultiItem;
        }

        // TODO: more descriptions are needed
        try
        {
            ProcessNode(execPlan);
        }
        catch(const std::exception& e)
        {
            // No fallback if the solution map wasn't used
            if constexpr(!probe_solution_map)
                throw;

            if(!execPlan.rootScheme)
                throw; // solution map was probed but no entry found therein

            if(LOG_TRACE_ENABLED())
            {
                (*LogSingleton::GetInstance().GetTraceOS())
                    << "Node couldn't be processed using solution map entry. Details: " << e.what()
                    << std::endl;
            }
            return BuildSingleDevicePlan<!probe_solution_map>(
                rootPlanData, location, loadOps, storeOps, partOfMultiPlan);
        }

        // Plan is compiled, no need to alloc twiddles + kargs etc
        if(rocfft_getenv("ROCFFT_INTERNAL_COMPILE_ONLY") == "1")
            return execPlanMultiItem;

        if(!PlanPowX(execPlan)) // PlanPowX enqueues the GPU kernels by function
        {
            throw std::runtime_error("Unable to create execution plan.");
        }

        // When running each solution during tuning, get the information to packet,
        // then we can dump the information to a table for analysis
        if(TuningBenchmarker::GetSingleton().IsProcessingTuning())
        {
            if(!GetTuningKernelInfo(execPlan))
                throw std::runtime_error("Unable to get the solution info.");
        }

        // We have the plan, set work memory requirements if this
        // plan will run on this rank
        if(execPlan.workBufSize)
        {
            // note: workBufSize counts in complex elements, not bytes
            execPlanMultiItem->workPtr = tempBuffers.emplace(
                location,
                execPlan.workBufSize
                    * element_size(precision, rocfft_array_type_complex_interleaved));
        }

        return execPlanMultiItem;
    }
    catch(std::exception&)
    {
        if(LOG_PLAN_ENABLED())
            PrintNode(*LogSingleton::GetInstance().GetPlanOS(), execPlan);
        throw;
    }
}

const rocfft_field_t& rocfft_plan_description_t::get_field_for(io_data_label io,
                                                               size_t        field_idx) const
{
    if(io != io_data_label::INPUT && io != io_data_label::OUTPUT)
        throw std::invalid_argument("Invalid io value given to " + ROCFFT_CURRENT_FUNCTION);
    const auto& io_fields = io == io_data_label::INPUT ? inFields : outFields;
    if(field_idx >= std::max(io_fields.size(), (size_t)1))
        throw std::invalid_argument("Invalid field index value given to "
                                    + ROCFFT_CURRENT_FUNCTION);
    if(!io_fields.empty())
        return io_fields[field_idx];
    // no field was actually set by the user, i.e., I/O data is undistributed and on the
    // current device (implicitly)
    const auto& single_dev_io_field
        = io == io_data_label::INPUT ? single_dev_ifield : single_dev_ofield;
    if(!single_dev_io_field)
        throw std::logic_error("Incomplete/unfinalized plan description encountered by "
                               + ROCFFT_CURRENT_FUNCTION);
    return *single_dev_io_field;
}

std::vector<size_t>
    rocfft_plan_t::CreateInputGatheringItemsIfNeeded(const NodeMetaData&      exec_plan_metadata,
                                                     const rocfft_location_t& exec_plan_location)
{
    std::vector<size_t> gather_plan_items; // to be returned;

    const auto in_loc = desc.expected_undistributed_location_for(io_data_label::INPUT);
    if(in_loc && *in_loc == exec_plan_location
       && exec_plan_metadata.input_buffer.ptr_type() == BufferPtr::PtrType::PTR_USER_IN)
    {
        // no need to gather, input data is readily available to the single-device execution plan
        return gather_plan_items;
    }

    const auto& input_bricks    = desc.get_field_for(io_data_label::INPUT).get_bricks();
    const auto  local_comm_rank = desc.get_local_comm_rank();
    const auto  input_buffers   = GatherUserBuffers(BufferPtr::user_input, input_bricks);
    const auto  input_elem_size = element_size(precision, desc.input_layout.get_array_type());
    // data layout to be observed by the final results of the data-gathering steps
    const auto single_dev_input_layout = exec_plan_metadata.layout_for(io_data_label::INPUT);

    // Load ops must execute in a kernel, so if they're present that
    // means we can't use a communication op as the first thing that
    // touches a brick.
    const bool need_apply_load_ops = desc.loadOps.enabled();

    // Create node that captures data-gathering steps
    std::unique_ptr<CommGather> gather_node;
    if(!need_apply_load_ops
       && std::all_of(input_bricks.begin(), input_bricks.end(), [&](const rocfft_brick_t& ibrick) {
              return ibrick.layout.is_continuous_in(single_dev_input_layout)
                     && (exec_plan_metadata.input_buffer.ptr_type() == BufferPtr::PtrType::PTR_TEMP
                         || ibrick.layout.is_contiguous());
          }))
    {
        // All inputs may and can be copied directly into the execution plan's input buffer
        gather_node              = std::make_unique<CommGather>(local_comm_rank,
                                                   precision,
                                                   desc.input_layout.get_array_type(),
                                                   exec_plan_location,
                                                   exec_plan_metadata.input_buffer);
        gather_node->description = "Gather input data of " + std::to_string(input_bricks.size())
                                   + " bricks directly into single-device plan's input buffer";
        for(size_t b_idx = 0; b_idx < input_bricks.size(); ++b_idx)
        {
            const auto& ibrick = input_bricks[b_idx];
            gather_node->AddOperation(local_comm_rank,
                                      {ibrick.location,
                                       input_buffers[b_idx],
                                       0 /* : srcOffset */,
                                       ibrick.layout.offset_in(single_dev_input_layout),
                                       ibrick.layout.buffer_element_count()});
        }
        gather_plan_items.push_back(AddMultiPlanItem(std::move(gather_node), {}));
    }
    else
    {
        // At least one of the inputs cannot be copied directly into the execution plan's
        // input buffer, or we have load ops. A temporary buffer is used to pack input buffers
        // locally before transposing it to match the data layout that's expected by the
        // execution plan.
        const data_set_t packed_layout = data_set_t::default_full_range(
            single_dev_input_layout.lengths(), single_dev_input_layout.batch());
        const auto packing_temp_buffer = tempBuffers.emplace(
            exec_plan_location, packed_layout.logical_count() * input_elem_size);
        gather_node = std::make_unique<CommGather>(local_comm_rank,
                                                   precision,
                                                   desc.input_layout.get_array_type(),
                                                   exec_plan_location,
                                                   packing_temp_buffer);

        gather_node->description = "Gather contiguously-packed input data chunks for "
                                   + std::to_string(input_bricks.size()) + " bricks";
        // save the raw pointer as gather_node will be moved below
        auto gather_node_raw_ptr = gather_node.get();
        // Add gather_node to the plan, operations are added to it below
        const auto gatherIdx = AddMultiPlanItem(std::move(gather_node), {});
        // Devices may need to pack their data (locally) before having it transferred
        // to packing_temp_buffer
        size_t packed_offset = 0;
        for(size_t b_idx = 0; b_idx < input_bricks.size(); ++b_idx)
        {
            const auto& ibrick = input_bricks[b_idx];

            if(!need_apply_load_ops && ibrick.layout.is_contiguous())
            {
                // a direct copy into packing_temp_buffer may be done
                gather_node_raw_ptr->AddOperation(local_comm_rank,
                                                  {ibrick.location,
                                                   input_buffers[b_idx],
                                                   0 /* : srcOffset */,
                                                   packed_offset,
                                                   ibrick.layout.logical_count()});
            }
            else
            {
                // Pre-pack data locally on the brick's device before transferring it
                // to packing_temp_buffer
                std::string local_pack_description
                    = "pack brick " + std::to_string(b_idx) + "'s input data on device "
                      + std::to_string(ibrick.location.device) + " (rank "
                      + std::to_string(ibrick.location.comm_rank) + ") before gather";
                const auto local_packed_chunk = tempBuffers.emplace(
                    ibrick.location, ibrick.layout.logical_count() * input_elem_size);
                const auto packIdx = AddMultiPlanItem(
                    transpose_brick(local_comm_rank,
                                    ibrick.location,
                                    ibrick.layout.lengths_and_batches(),
                                    precision,
                                    desc.input_layout.get_array_type(),
                                    input_buffers[b_idx],
                                    0 /* : offsetIn */,
                                    ibrick.layout.strides_and_distances(),
                                    local_packed_chunk,
                                    0 /* : offsetOut */,
                                    ibrick.layout.contiguous_strides_and_distances(),
                                    std::move(local_pack_description),
                                    need_apply_load_ops ? desc.loadOps : std::optional<LoadOps>{}),
                    {});
                AddAntecedent(gatherIdx, packIdx);

                gather_node_raw_ptr->AddOperation(local_comm_rank,
                                                  {ibrick.location,
                                                   local_packed_chunk,
                                                   0 /* : srcOffset */,
                                                   packed_offset,
                                                   ibrick.layout.logical_count()});
            }
            std::string description
                = "unpack brick " + std::to_string(b_idx)
                  + "'s contiguous data chunk into single-device plan's input buffer";
            gather_plan_items.push_back(
                AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                 exec_plan_location,
                                                 ibrick.layout.lengths_and_batches(),
                                                 precision,
                                                 desc.input_layout.get_array_type(),
                                                 packing_temp_buffer,
                                                 packed_offset,
                                                 ibrick.layout.contiguous_strides_and_distances(),
                                                 exec_plan_metadata.input_buffer,
                                                 ibrick.layout.offset_in(single_dev_input_layout),
                                                 single_dev_input_layout.strides_and_distances(),
                                                 std::move(description)),
                                 {gatherIdx}));
            packed_offset += ibrick.layout.logical_count();
        }
    }
    return gather_plan_items;
}

std::vector<size_t> rocfft_plan_t::CreateOutputScatteringItemsIfNeeded(
    const NodeMetaData&            exec_plan_metadata,
    const rocfft_location_t&       exec_plan_location,
    const std::optional<StoreOps>& dev_specific_store_ops)
{
    std::vector<size_t> scatter_plan_items; // to be returned;

    const auto out_loc = desc.expected_undistributed_location_for(io_data_label::OUTPUT);
    if(out_loc && *out_loc == exec_plan_location
       && exec_plan_metadata.output_buffer.ptr_type()
              == (placement == rocfft_placement_inplace ? BufferPtr::PtrType::PTR_USER_IN
                                                        : BufferPtr::PtrType::PTR_USER_OUT))
    {
        // no need to scatter, output data is written directly by the single-device execution plan
        return scatter_plan_items;
    }

    const auto& output_bricks   = desc.get_field_for(io_data_label::OUTPUT).get_bricks();
    const auto  local_comm_rank = desc.get_local_comm_rank();
    // in-place plans write their results into the user's input buffers
    const auto output_buffers = GatherUserBuffers(
        placement == rocfft_placement_inplace ? BufferPtr::user_input : BufferPtr::user_output,
        output_bricks);
    const auto output_elem_size = element_size(precision, desc.output_layout.get_array_type());
    // data layout of the results to be scattered
    const auto single_dev_output_layout = exec_plan_metadata.layout_for(io_data_label::OUTPUT);

    // Store ops must execute in a kernel, so if they're present that
    // means we can't use a communication op as the last thing that
    // touches a brick.
    const bool need_apply_store_ops = dev_specific_store_ops && dev_specific_store_ops->enabled();

    // Create node that captures data-scattering steps
    std::unique_ptr<CommScatter> scatter_node;
    if(!need_apply_store_ops
       && std::all_of(
           output_bricks.begin(), output_bricks.end(), [&](const rocfft_brick_t& obrick) {
               return obrick.layout.is_continuous_in(single_dev_output_layout)
                      && obrick.layout.is_contiguous();
           }))
    {
        // All outputs are continuous chunks of the execution plan's output buffer and the
        // chunks may be transferred directly
        scatter_node              = std::make_unique<CommScatter>(precision,
                                                     desc.output_layout.get_array_type(),
                                                     exec_plan_location,
                                                     exec_plan_metadata.output_buffer);
        scatter_node->description = "Scatter single-device plan's output buffer directly to "
                                    + std::to_string(output_bricks.size()) + " bricks";
        for(size_t b_idx = 0; b_idx < output_bricks.size(); ++b_idx)
        {
            const auto& obrick = output_bricks[b_idx];
            scatter_node->AddOperation(local_comm_rank,
                                       {obrick.location,
                                        output_buffers[b_idx],
                                        obrick.layout.offset_in(single_dev_output_layout),
                                        0 /* : destOffset*/,
                                        obrick.layout.buffer_element_count()});
        }
        scatter_plan_items.push_back(AddMultiPlanItem(std::move(scatter_node), {}));
    }
    else
    {
        // At least one of the outputs cannot be copied directly from the execution plan's
        // output buffer, or we have store ops. A temporary buffer is used to pack the successive
        // output chunks contiguously. These (contiguous) chunks are then scattered and unpacked
        // into their respective destinations.
        const data_set_t packed_layout = data_set_t::default_full_range(
            single_dev_output_layout.lengths(), single_dev_output_layout.batch());
        const auto packing_temp_buffer = tempBuffers.emplace(
            exec_plan_location, packed_layout.logical_count() * output_elem_size);
        scatter_node              = std::make_unique<CommScatter>(precision,
                                                     desc.output_layout.get_array_type(),
                                                     exec_plan_location,
                                                     packing_temp_buffer);
        scatter_node->description = "Scatter contiguously-packed output data chunks for "
                                    + std::to_string(output_bricks.size()) + " bricks";
        // save the raw pointer as scatter_node will be moved below
        auto scatter_node_raw_ptr = scatter_node.get();
        // Add scatter_node to the plan, operations are added to it below
        const auto scatter_idx = AddMultiPlanItem(std::move(scatter_node), {});
        // Devices may need to unpack their data (locally) after having received it from
        // packing_temp_buffer
        size_t packed_offset = 0;
        for(size_t b_idx = 0; b_idx < output_bricks.size(); b_idx++)
        {
            const auto& obrick = output_bricks[b_idx];
            std::string description
                = "pack brick " + std::to_string(b_idx) + "'s output data on device "
                  + std::to_string(obrick.location.device) + " (rank "
                  + std::to_string(obrick.location.comm_rank) + ") before scatter";

            const auto packIdx = AddMultiPlanItem(
                transpose_brick(local_comm_rank,
                                exec_plan_location,
                                obrick.layout.lengths_and_batches(),
                                precision,
                                desc.output_layout.get_array_type(),
                                exec_plan_metadata.output_buffer,
                                obrick.layout.offset_in(single_dev_output_layout),
                                single_dev_output_layout.strides_and_distances(),
                                packing_temp_buffer,
                                packed_offset,
                                obrick.layout.contiguous_strides_and_distances(),
                                std::move(description)),
                {});
            AddAntecedent(scatter_idx, packIdx);
            scatter_plan_items.push_back(packIdx);
            if(!need_apply_store_ops && obrick.layout.is_contiguous())
            {
                // Bricks are packed to be contiguous - if output is the
                // same shape, then there's no need for unpacking
                scatter_node_raw_ptr->AddOperation(local_comm_rank,
                                                   {obrick.location,
                                                    output_buffers[b_idx],
                                                    packed_offset,
                                                    0 /* : destOffset */,
                                                    obrick.layout.logical_count()});
            }
            else
            {
                // allocate memory for packed data chunk local to destination device
                const auto local_packed_chunk = tempBuffers.emplace(
                    obrick.location, obrick.layout.logical_count() * output_elem_size);

                // send the data
                scatter_node_raw_ptr->AddOperation(local_comm_rank,
                                                   {obrick.location,
                                                    local_packed_chunk,
                                                    packed_offset,
                                                    0 /* : destOffset */,
                                                    obrick.layout.logical_count()});

                // unpack data after sending
                description = "unpack brick " + std::to_string(b_idx)
                              + "'s contiguous data chunk into user's output buffer";

                AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                 obrick.location,
                                                 obrick.layout.lengths_and_batches(),
                                                 precision,
                                                 desc.output_layout.get_array_type(),
                                                 local_packed_chunk,
                                                 0 /* : offsetIn */,
                                                 obrick.layout.contiguous_strides_and_distances(),
                                                 output_buffers[b_idx],
                                                 0 /* : offsetOut */,
                                                 obrick.layout.strides_and_distances(),
                                                 std::move(description),
                                                 std::nullopt,
                                                 need_apply_store_ops ? dev_specific_store_ops
                                                                      : std::optional<StoreOps>{}),
                                 {scatter_idx});
            }
            packed_offset += obrick.layout.logical_count();
        }
    }
    return scatter_plan_items;
}

void rocfft_plan_t::MakeSingleDevPlanWithGatherScatterIfNeeded()
{
    // The single-device execution plan item always operates on the current device.
    // NOTE: until we have public API allowing users to set work buffers for
    // more than one device (the current one, implicitly), the execution plan
    // should not be instructed to operate on another device, as it may be
    // incapable of accessing any user-provided work buffer if peer-to-peer
    // device access is not enabled.
    const auto exec_plan_location = rocfft_location_t::rank0_current_device();
    const bool plan_is_single_dev = desc.has_undistributed_io_on_current_location();
    auto       exec_plan_metadata = get_single_dev_exec_plan_metadata(exec_plan_location);
    if(plan_is_single_dev
       && (exec_plan_metadata.input_buffer.ptr_type() == BufferPtr::PTR_TEMP
           || exec_plan_metadata.output_buffer.ptr_type() == BufferPtr::PTR_TEMP))
    {
        throw std::logic_error("Temporary I/O buffers were unexpectedly created for a "
                               "single-device plan configuration.");
    }

    // Create gathering/scattering items up front if they're necessary
    std::vector<size_t> gather_items;
    std::vector<size_t> scatter_items;
    if(!plan_is_single_dev)
        gather_items = CreateInputGatheringItemsIfNeeded(exec_plan_metadata, exec_plan_location);

    auto dev_specific_store_ops = StoreOps::copy_device_specific(desc.storeOps);

    if(!plan_is_single_dev)
        scatter_items = CreateOutputScatteringItemsIfNeeded(
            exec_plan_metadata, exec_plan_location, dev_specific_store_ops);

    // If they were created, gather/scatter items will execute load
    // ops and device-specific store ops.  But if they were not
    // created (either because the plan really is single-device, or
    // because no gather/scatter step was necessary, then the
    // single-device plan needs to execute them.

    std::optional<StoreOps> single_dev_store_ops;
    if(scatter_items.empty())
    {
        // No scatter was needed, single device plan run the entire plan-level op
        single_dev_store_ops = desc.storeOps;
    }
    else
    {
        // Scatter would have run device-specific ops, single-device
        // plan needs to run the device-independent bits.
        single_dev_store_ops = StoreOps::copy_device_independent(desc.storeOps);
    }

    auto exec_item
        = BuildSingleDevicePlan(exec_plan_metadata,
                                exec_plan_location,
                                gather_items.empty() ? desc.loadOps : std::optional<LoadOps>{},
                                single_dev_store_ops,
                                !plan_is_single_dev);

    // Add single-device plan (dependent on gathering to happen
    // first) to the multi-plan
    exec_item->description     = "Single-device FFT execution plan";
    const auto exec_item_index = AddMultiPlanItem(std::move(exec_item), gather_items);

    // Scatter items were already added to the multi-plan but do not
    // yet depend on the single-device plan.  Add that dependency
    // now.
    for(auto scatterItem : scatter_items)
    {
        AddAntecedent(scatterItem, exec_item_index);
    }
}

rocfft_plan_t::embarrassingly_parallel_fft::embarrassingly_parallel_fft(
    rocfft_transform_type   fft_type_,
    rocfft_result_placement placement_,
    rocfft_precision        precision_,
    const field_view_t&     input_view_,
    const field_view_t&     output_view_)
    : fft_type(fft_type_)
    , placement(placement_)
    , precision(precision_)
    , input(input_view_)
    , output(output_view_)
{
    // validate object:
    if(input.field.empty())
    {
        throw std::invalid_argument("Empty input field view given to " + ROCFFT_CURRENT_FUNCTION);
    }

    if(!input.field.get_global_data_range().is_dimensionally_consistent_with(
           output.field.get_global_data_range()))
    {
        throw std::invalid_argument(
            "Dimensionally-inconsistent input and output field views given to "
            + ROCFFT_CURRENT_FUNCTION);
    }

    if(!input.field.has_undistributed_length_axes()
       || !output.field.has_undistributed_length_axes())
    {
        throw std::invalid_argument(
            ROCFFT_CURRENT_FUNCTION
            + " requires the input and output field to have undistributed length axes.");
    }

    if(input.field.num_bricks() != output.field.num_bricks())
    {
        throw std::invalid_argument("Different number of operation-defining bricks in input and "
                                    "output field views given to "
                                    + ROCFFT_CURRENT_FUNCTION);
    }

    if(input.precision != precision || output.precision != precision)
    {
        throw std::invalid_argument(
            "Input and output field views' precisions must match the precision given to "
            + ROCFFT_CURRENT_FUNCTION);
    }

    if(placement == rocfft_placement_inplace && input.buffers != output.buffers)
    {
        throw std::invalid_argument("Different buffers in input and output views given to "
                                    + ROCFFT_CURRENT_FUNCTION + " for in-place operations");
    }

    // validate array types
    for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
    {
        const auto expected_array_type
            = is_real_domain(fft_type, io)
                  ? rocfft_array_type_real
                  : (is_hermitian_domain(fft_type, io) ? rocfft_array_type_hermitian_interleaved
                                                       : rocfft_array_type_complex_interleaved);
        const auto& actual_array_type
            = io == io_data_label::INPUT ? input.array_type : output.array_type;
        if(actual_array_type != expected_array_type)
        {
            throw std::invalid_argument("Invalid array type for " + to_str(io)
                                        + " view detected by " + ROCFFT_CURRENT_FUNCTION);
        }
    }

    const auto axes_in_embedding
        = input.field.get_brick(0).layout.corresponding_axes_in_embedding();

    if(dft_is_real(fft_type)
       && std::none_of(axes_in_embedding.begin(),
                       axes_in_embedding.end(),
                       [](const size_t& axis_idx) { return axis_idx == 0; }))
    {
        throw std::invalid_argument("Embedding's innermost lengths must be captured for "
                                    "embarrassingly-parallel real transforms");
    }

    for(size_t op_idx = 0; op_idx < input.field.num_bricks(); op_idx++)
    {
        const auto& ibrick = input.field.get_brick(op_idx);
        const auto& obrick = output.field.get_brick(op_idx);
        if(ibrick.location != obrick.location)
        {
            throw std::invalid_argument("Different I/O locations for operation "
                                        + std::to_string(op_idx) + " detected by "
                                        + ROCFFT_CURRENT_FUNCTION + " (not supported).");
        }

        if(ibrick.layout.corresponding_axes_in_embedding() != axes_in_embedding
           || obrick.layout.corresponding_axes_in_embedding() != axes_in_embedding)
        {
            throw std::invalid_argument("Inconsistent embeddings for operation "
                                        + std::to_string(op_idx) + " detected by "
                                        + ROCFFT_CURRENT_FUNCTION);
        }
        if(placement == rocfft_placement_inplace)
        {
            const bool innermost_output_length_is_odd = obrick.layout.lengths()[0] % 2 == 1;
            const auto tmp = ibrick.layout.get_other_inplace_data_set_for(
                io_data_label::OUTPUT, fft_type, innermost_output_length_is_odd);
            if(!tmp || *tmp != obrick.layout)
            {
                throw std::invalid_argument("Inconsistent I/O layouts for in-place operation "
                                            + std::to_string(op_idx) + " detected by "
                                            + ROCFFT_CURRENT_FUNCTION);
            }
        }
    }
}

std::string rocfft_plan_t::embarrassingly_parallel_fft::get_description() const
{
    const auto axes_in_embedding = get_axes_in_embedding();

    std::stringstream desc;
    desc << "Embarrassingly parallel FFT along dimension";
    if(axes_in_embedding.size() > 1)
        desc << "s";
    desc << " {" << axes_in_embedding[0];
    for(size_t embed_dim_idx = 1; embed_dim_idx < axes_in_embedding.size(); embed_dim_idx++)
        desc << ", " << std::to_string(axes_in_embedding[embed_dim_idx]);
    desc << "}";
    return desc.str();
}

std::string rocfft_plan_t::embarrassingly_parallel_fft::get_group() const
{
    auto ret = get_description();
    // replace space characters by `_` and convert everything to lower
    for(char& c : ret)
    {
        if(c == ' ')
            c = '_';
        else
            c = std::tolower(c);
    }
    const std::set<char> to_erase = {',', '{', '}'};
    // erase characters present in to_erase
    ret.erase(std::remove_if(ret.begin(),
                             ret.end(),
                             [&to_erase](const auto& c) { return to_erase.contains(c); }),
              ret.end());
    return ret;
}

std::vector<size_t> rocfft_plan_t::create_plan_items_for(
    const rocfft_plan_t::embarrassingly_parallel_fft& fft_operations,
    const std::vector<size_t>&                        antecedents)
{
    std::vector<size_t> new_plan_items(fft_operations.input.field.num_bricks());

    for(size_t i = 0; i < fft_operations.input.field.num_bricks(); ++i)
    {
        const auto&         ibrick   = fft_operations.input.field.get_brick(i);
        const auto&         obrick   = fft_operations.output.field.get_brick(i);
        const auto          item_loc = ibrick.location;
        std::vector<size_t> item_dependencies;
        for(auto item : antecedents)
        {
            // The sub-dimensional FFT must not start before its input data
            // is ready to read and they mustn't overwrite other items' input
            // data before they've consumed it
            if(multiPlan[item]->WritesToBuffer(fft_operations.input.buffers[i])
               || multiPlan[item]->ReadsFromBuffer(fft_operations.output.buffers[i]))
                item_dependencies.push_back(item);
        }

        // TODO: make NodeMetaData use data_set_t structs and transfer them unscathed
        NodeMetaData rootPlanData(nullptr);
        auto         ilengths_with_batches   = ibrick.layout.lengths_and_batches();
        auto         olengths_with_batches   = obrick.layout.lengths_and_batches();
        auto         istrides_with_distances = ibrick.layout.strides_and_distances();
        auto         ostrides_with_distances = obrick.layout.strides_and_distances();

        rootPlanData.batch = ilengths_with_batches.back();
        rootPlanData.iDist = istrides_with_distances.back();
        rootPlanData.oDist = ostrides_with_distances.back();
        ilengths_with_batches.pop_back();
        olengths_with_batches.pop_back();
        istrides_with_distances.pop_back();
        ostrides_with_distances.pop_back();

        rootPlanData.dimension         = ibrick.layout.get_len_rank();
        rootPlanData.length            = ilengths_with_batches;
        rootPlanData.outputLength      = olengths_with_batches;
        rootPlanData.inStride          = istrides_with_distances;
        rootPlanData.outStride         = ostrides_with_distances;
        rootPlanData.direction         = dft_is_forward(fft_operations.fft_type) ? -1 : 1;
        rootPlanData.rootTransformType = fft_operations.fft_type;
        rootPlanData.placement         = fft_operations.placement;
        rootPlanData.precision         = fft_operations.precision;
        rootPlanData.inArrayType       = fft_operations.input.array_type;
        rootPlanData.outArrayType      = fft_operations.output.array_type;
        // scoping device for device properties
        {
            rocfft_scoped_device dev(item_loc.device);
            rootPlanData.deviceProp = get_curr_device_prop();
        }
        auto singlePlan       = BuildSingleDevicePlan(rootPlanData,
                                                item_loc,
                                                fft_operations.get_load_ops(),
                                                fft_operations.get_store_ops(),
                                                true);
        singlePlan->mgpuPlan  = true;
        singlePlan->inputPtr  = fft_operations.input.buffers[i];
        singlePlan->outputPtr = fft_operations.output.buffers[i];

        auto transformItem = AddMultiPlanItem(std::move(singlePlan), item_dependencies);
        multiPlan[transformItem]->group = fft_operations.get_group();
        multiPlan[transformItem]->description
            = fft_operations.get_description() + " by device " + item_loc.str()
              + " (matching brick location for operation index " + std::to_string(i) + ")";

        new_plan_items[i] = transformItem;
    }
    return new_plan_items;
}

// Transform (complex-complex FFT) one dimension of a brick, by
// adding a multi-plan item to the rocfft_plan_t, and return the new
// item's index.  A brick is on a single device and has the specified
// length and stride.  Input and output may point to the same buffer.
//
// The specified dimension is assumed to be contiguous on the brick.
// Other dimensions (including batch) may have any length (including
// length 1).
//
// Specified antecedent items are required to complete before this
// new item will begin execution.
//
// NOTE: lengths and stride include batch dimension
size_t rocfft_plan_t::C2CBrickOneDimension(size_t                         dimIdx,
                                           rocfft_location_t              location,
                                           const std::vector<size_t>&     lengths,
                                           const std::vector<size_t>&     stride,
                                           BufferPtr                      input,
                                           BufferPtr                      output,
                                           const std::optional<LoadOps>&  loadOps,
                                           const std::optional<StoreOps>& storeOps,
                                           const std::vector<size_t>&     antecedents)
{
    auto transformLengths = lengths;
    auto transformStride  = stride;

    // move the dimension-we-want-to-transform to the front
    std::swap(transformLengths.front(), transformLengths[dimIdx]);
    std::swap(transformStride.front(), transformStride[dimIdx]);

    NodeMetaData rootPlanData(nullptr);

    rootPlanData.batch = transformLengths.back();
    rootPlanData.iDist = transformStride.back();
    rootPlanData.oDist = transformStride.back();
    transformLengths.pop_back();
    transformStride.pop_back();

    rootPlanData.dimension = 1;
    rootPlanData.length    = transformLengths;
    rootPlanData.inStride  = transformStride;
    rootPlanData.outStride = transformStride;
    rootPlanData.direction = transformType == rocfft_transform_type_complex_forward
                                     || transformType == rocfft_transform_type_real_forward
                                 ? -1
                                 : 1;
    rootPlanData.placement
        = input == output ? rocfft_placement_inplace : rocfft_placement_notinplace;
    rootPlanData.precision         = precision;
    rootPlanData.inArrayType       = rocfft_array_type_complex_interleaved;
    rootPlanData.outArrayType      = rocfft_array_type_complex_interleaved;
    rootPlanData.rootTransformType = transformType;
    rootPlanData.deviceProp        = get_curr_device_prop();
    rootPlanData.input_buffer      = input;
    rootPlanData.output_buffer     = output;

    auto singlePlan = BuildSingleDevicePlan(rootPlanData, location, loadOps, storeOps, true);
    return AddMultiPlanItem(std::move(singlePlan), antecedents);
}

void rocfft_plan_t::C2CField(const rocfft_field_t&          field,
                             const std::vector<size_t>&     fftDims,
                             std::vector<BufferPtr>&        input,
                             std::vector<BufferPtr>&        output,
                             const std::optional<LoadOps>&  loadOps,
                             const std::optional<StoreOps>& storeOps,
                             const std::vector<size_t>&     inputAntecedents,
                             std::vector<size_t>&           outputItems)
{
    outputItems.resize(field.num_bricks());

    for(size_t i = 0; i < field.num_bricks(); ++i)
    {
        const auto& inBrick = field.get_brick(i);

        std::vector<size_t> antecedents;
        BufferPtr           fftInput = input[i];
        for(auto item : inputAntecedents)
        {
            if(multiPlan[item]->WritesToBuffer(fftInput))
                antecedents.push_back(item);
        }

        for(auto dimIdx : fftDims)
        {
            // apply load ops to first dimension we transform and store ops to the last
            std::optional<LoadOps> appliedLoadOps
                = dimIdx == fftDims.front() ? loadOps : std::nullopt;
            std::optional<StoreOps> appliedStoreOps
                = dimIdx == fftDims.back() ? storeOps : std::nullopt;

            auto transformItem              = C2CBrickOneDimension(dimIdx,
                                                      inBrick.location,
                                                      inBrick.layout.lengths_and_batches(),
                                                      inBrick.layout.strides_and_distances(),
                                                      fftInput,
                                                      output[i],
                                                      appliedLoadOps,
                                                      appliedStoreOps,
                                                      antecedents);
            multiPlan[transformItem]->group = "fft_dim_" + std::to_string(dimIdx);
            multiPlan[transformItem]->description
                = "FFT dim " + std::to_string(dimIdx) + " brick " + std::to_string(i);

            antecedents    = {transformItem};
            outputItems[i] = transformItem;
            fftInput       = output[i];
        }
    }
}

// Return a transposed field layout that makes the specified
// dimension contiguous on all bricks.  Length covers the whole field
// and includes batch dimension.  Input field is provided so we can
// distribute output bricks among the same devices that the input
// bricks are distributed to.
static rocfft_field_t MakeFieldDimContiguous(const rocfft_field_t&      field,
                                             const std::vector<size_t>& length,
                                             size_t                     dimIdx)
{
    std::vector<rocfft_brick_t> out_bricks = field.get_bricks();
    // find first dim that's not the one we're making contiguous and
    // is at least as big as the number of bricks - we can split on
    // that dimension
    std::optional<size_t> splitDim;
    for(size_t dim = 0; dim < length.size(); ++dim)
    {
        if(dim != dimIdx && length[dim] >= field.num_bricks())
            splitDim = dim;
    }
    if(!splitDim)
        throw std::runtime_error("not enough lengths to split to make dim contiguous");

    std::vector<size_t> brick_lower(length.size()), brick_upper(length.size()),
        brick_strides(length.size());
    for(size_t i = 0; i < field.num_bricks(); ++i)
    {
        // reset lower and upper to origin and max
        std::fill(brick_lower.begin(), brick_lower.end(), 0);
        std::copy(length.begin(), length.end(), brick_upper.begin());

        // divide up the split dim
        brick_lower[*splitDim] = length[*splitDim] / out_bricks.size() * i;
        // last brick needs to include the whole length
        if(i == out_bricks.size() - 1)
            brick_upper[*splitDim] = length[*splitDim];
        else
            brick_upper[*splitDim] = length[*splitDim] / out_bricks.size() * (i + 1);
        // set strides - contiguous dim has stride 1
        size_t dist           = 1;
        brick_strides[dimIdx] = dist;
        dist *= (brick_upper[dimIdx] - brick_lower[dimIdx]);
        // split dim is contiguous after that
        brick_strides[*splitDim] = dist;
        dist *= (brick_upper[*splitDim] - brick_lower[*splitDim]);
        // fill in remaining strides
        for(size_t s = 0; s < brick_strides.size(); ++s)
        {
            if(s == dimIdx || s == *splitDim)
                continue;
            brick_strides[s] = dist;
            dist *= (brick_upper[s] - brick_lower[s]);
        }

        out_bricks[i].layout = data_set_t{brick_lower, brick_upper, brick_strides};
    }
    return rocfft_field_t{std::move(out_bricks)};
}

std::vector<size_t> rocfft_plan_t::GlobalTranspose(const field_view_t&        input,
                                                   const field_view_t&        output,
                                                   const std::vector<size_t>& antecedents)
{
    if(input.precision != output.precision)
        throw std::invalid_argument(
            "Inconsistent precisions between input and output field views given to "
            + ROCFFT_CURRENT_FUNCTION);
    if(array_type_is_complex(input.array_type) != array_type_is_complex(output.array_type))
        throw std::invalid_argument(
            "Inconsistent array types between input and output field views given to "
            + ROCFFT_CURRENT_FUNCTION);
    if(input.field.get_global_data_range() != output.field.get_global_data_range())
        throw std::invalid_argument(
            "Inconsistent full data ranges between input and output field views given to "
            + ROCFFT_CURRENT_FUNCTION);

#ifdef ROCFFT_RCCL_ENABLE
    // prefer RCCL when a communicator is available; on any failure
    // (e.g. mismatch between brick locations and the RCCL communicator's locations) fall
    // through to the P2P / A2A paths below.
    if(rccl)
    {
        // GlobalTransposeRCCL appends to multiPlan as it builds,
        // on failure roll back to this size so the fallback path does not
        // run alongside orphaned RCCL items
        const size_t multiPlanRollback = multiPlan.size();
        // orphaned temp buffers would still be counted in the work size
        const size_t        tempBuffersRollback = tempBuffers.size();
        std::vector<size_t> ret;
        int                 rccl_ok = 0;
        try
        {
            ret     = GlobalTransposeRCCL(input, output, antecedents);
            rccl_ok = 1;
        }
        catch(const std::exception& e)
        {
            if(LOG_PLAN_ENABLED())
                *LogSingleton::GetInstance().GetPlanOS()
                    << "GlobalTransposeRCCL could not be used, falling back to P2P/A2A: "
                    << e.what() << std::endl;
        }
        catch(...)
        {
            if(LOG_PLAN_ENABLED())
                *LogSingleton::GetInstance().GetPlanOS()
                    << "Unexpected exception type thrown by GlobalTransposeRCCL, "
                       "falling back to P2P/A2A"
                    << std::endl;
        }
#ifdef ROCFFT_MPI_ENABLE
        // all ranks must pick the same path, else RCCL and MPI peers wait on each other
        if(desc.get_local_comm_size() > 1)
        {
            if(MPI_Allreduce(MPI_IN_PLACE, &rccl_ok, 1, MPI_INT, MPI_MIN, desc.mpi_comm)
               != MPI_SUCCESS)
                throw std::runtime_error("MPI_Allreduce failed in " + ROCFFT_CURRENT_FUNCTION);
            if(!rccl_ok && LOG_PLAN_ENABLED())
                *LogSingleton::GetInstance().GetPlanOS()
                    << "GlobalTransposeRCCL failed on some ranks, falling back to P2P/A2A"
                    << std::endl;
        }
#endif
        if(rccl_ok)
            return ret;

        // discard any partially-built RCCL items before falling back
        multiPlan.resize(multiPlanRollback);
        multiPlanAntecedents.resize(multiPlanRollback);
        tempBuffers.truncate(tempBuffersRollback);
    }
#endif

    // GlobalTransposeA2A keeps a single send/recv slot per peer rank and throws on ranks
    // with nothing to send or receive: each rank must own exactly one brick on either side
    const auto comm_size = static_cast<size_t>(desc.get_local_comm_size());
    if(comm_size > 1 && input.field.num_bricks() == comm_size
       && output.field.num_bricks() == comm_size && input.field.ranks().size() == comm_size
       && output.field.ranks().size() == comm_size)
    {
        // GlobalTransposeA2A will use MPI_Ialltoall when possible,
        // falling back to MPI_Ialltoallv otherwise
        return GlobalTransposeA2A(input, output, antecedents);
    }
    return GlobalTransposeP2P(input, output, antecedents);
}

#ifdef ROCFFT_RCCL_ENABLE
std::vector<size_t> rocfft_plan_t::GlobalTransposeRCCL(const field_view_t&        input,
                                                       const field_view_t&        output,
                                                       const std::vector<size_t>& antecedents)
{
    const auto        elem_size       = element_size(precision, input.array_type);
    const auto        local_comm_rank = desc.get_local_comm_rank();
    const std::string itemGroup
        = "rccl_transpose_from_" + input.group_name + "_into_" + output.group_name;
    std::vector<size_t> ret;

    const size_t nbricks_in  = input.field.num_bricks();
    const size_t nbricks_out = output.field.num_bricks();

    // dependencies of an op that reads input brick i: the subset of
    // antecedents that write to that brick's buffer.  matches the
    // pattern used in GlobalTransposeP2P.
    auto deps_reading_input = [&](size_t inBrickIdx) {
        std::vector<size_t> deps;
        std::for_each(antecedents.begin(), antecedents.end(), [&](const size_t& item) {
            if(multiPlan[item]->WritesToBuffer(input.buffers[inBrickIdx]))
                deps.push_back(item);
        });
        return deps;
    };

    // compute all input/output brick intersections and check alltoall eligibility.
    // alltoall eligibility requires:
    //   (a) same brick count on input and output (>= 2),
    //   (b) one brick per location on both sides (no duplicates),
    //   (c) input and output cover the same set of locations,
    //   (d) the RCCL communicator covers exactly that location set,
    //   (e) the intersection pattern is a complete N x N exchange with
    //       a uniform per-pair element count.
    struct IntersectionInfo
    {
        size_t     inBrickIdx;
        size_t     outBrickIdx;
        data_set_t intersection;
    };
    std::vector<IntersectionInfo> intersections;

    std::set<rocfft_location_t> in_locs, out_locs;
    for(const auto& brick : input.field.get_bricks())
        in_locs.insert(brick.location);
    for(const auto& brick : output.field.get_bricks())
        out_locs.insert(brick.location);

    const auto                        rccl_locs_vec = rccl.get_locations();
    const std::set<rocfft_location_t> rccl_locs(rccl_locs_vec.begin(), rccl_locs_vec.end());

    bool alltoall_eligible = (nbricks_in == nbricks_out) && (nbricks_in >= 2)
                             && (in_locs.size() == nbricks_in) && (out_locs.size() == nbricks_in)
                             && (in_locs == out_locs) && (rccl_locs == in_locs);

    size_t uniform_count      = 0;
    size_t cross_device_count = 0;

    for(size_t inBrickIdx = 0; inBrickIdx < nbricks_in; ++inBrickIdx)
    {
        const auto& inBrick = input.field.get_brick(inBrickIdx);
        for(size_t outBrickIdx = 0; outBrickIdx < nbricks_out; ++outBrickIdx)
        {
            const auto& outBrick = output.field.get_brick(outBrickIdx);

            auto xsect
                = data_set_t::make_contiguous_intersection_of(inBrick.layout, outBrick.layout);
            if(xsect.is_empty())
                continue;

            const bool   same_dev = (inBrick.location == outBrick.location);
            const size_t count    = xsect.logical_count();
            intersections.push_back({inBrickIdx, outBrickIdx, std::move(xsect)});

            if(!same_dev)
            {
                ++cross_device_count;
                if(uniform_count == 0)
                    uniform_count = count;
                else if(count != uniform_count)
                    alltoall_eligible = false;
            }
        }
    }

    // (e): with (b)-(c) above this guarantees that each ordered pair
    // of distinct devices contributes exactly one cross-device
    // intersection of size uniform_count.
    if(cross_device_count != nbricks_in * (nbricks_in - 1))
        alltoall_eligible = false;

    // two RCCL collective strategies are supported:
    // 1. ncclAlltoAll with disjoint per-device send/recv buffers.
    //    used when the transpose pattern is alltoall_eligible.
    // 2. grouped ncclSend/ncclRecv with per-transfer pack/recv
    //    buffers.  used whenever the pattern is not alltoall_eligible:
    //    2D/3D grid decompositions, non-uniform brick sizes, or sparse
    //    intersection patterns.
    // ROCFFT_RCCL_BACKEND=grouped overrides the selection and forces
    // the grouped path even when alltoall is eligible.
    enum class RcclBackend
    {
        AllToAll,
        Grouped,
    };
    static const RcclBackend backend_choice = []() {
        auto v = rocfft_getenv("ROCFFT_RCCL_BACKEND");
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if(v == "grouped" || v == "send_recv")
            return RcclBackend::Grouped;
        return RcclBackend::AllToAll;
    }();

    const bool use_alltoall = alltoall_eligible && backend_choice == RcclBackend::AllToAll;

    if(LOG_PLAN_ENABLED())
    {
        if(use_alltoall)
            log_plan("RCCL backend: using ncclAlltoAll (disjoint buffers, "
                     "uniform count_per_rank="
                     + std::to_string(uniform_count) + ", nbricks_in=" + std::to_string(nbricks_in)
                     + ")\n");
        else
        {
            const char* reason = (backend_choice == RcclBackend::Grouped)
                                     ? (alltoall_eligible ? ", forced via ROCFFT_RCCL_BACKEND" : "")
                                     : ", pattern not alltoall-eligible";
            log_plan(std::string("RCCL backend: using grouped ncclSend/ncclRecv (")
                     + std::to_string(cross_device_count) + " cross-device transfers, "
                     + std::to_string(nbricks_in) + " input bricks" + reason + ")\n");
        }
    }

    // same-device intersections are handled identically by both paths.
    for(const auto& info : intersections)
    {
        const auto& inBrick  = input.field.get_brick(info.inBrickIdx);
        const auto& outBrick = output.field.get_brick(info.outBrickIdx);
        if(!(inBrick.location == outBrick.location))
            continue;

        auto transposeIdx
            = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                               inBrick.location,
                                               info.intersection.lengths_and_batches(),
                                               precision,
                                               input.array_type,
                                               input.buffers[info.inBrickIdx],
                                               info.intersection.offset_in(inBrick.layout),
                                               inBrick.layout.strides_and_distances(),
                                               output.buffers[info.outBrickIdx],
                                               info.intersection.offset_in(outBrick.layout),
                                               outBrick.layout.strides_and_distances(),
                                               "local transpose"),
                               deps_reading_input(info.inBrickIdx));
        multiPlan[transposeIdx]->group = itemGroup;
        ret.push_back(transposeIdx);
    }

    if(use_alltoall)
    {
        // a2aSendBufs / a2aRecvBufs are indexed by NCCL rank: entry r
        // lives on rccl_locs_vec[r]. Remote ranks get placeholder leases.
        //   a2aSendBufs[r]: slot[dst_rank] at offset dst_rank * uniform_count
        //   a2aRecvBufs[r]: slot[src_rank] at offset src_rank * uniform_count
        const size_t           nranks = rccl_locs_vec.size();
        std::vector<BufferPtr> a2aSendBufs;
        std::vector<BufferPtr> a2aRecvBufs;
        a2aSendBufs.reserve(nranks);
        a2aRecvBufs.reserve(nranks);
        for(size_t r = 0; r < nranks; ++r)
        {
            a2aSendBufs.emplace_back(
                tempBuffers.emplace(rccl_locs_vec[r], nranks * uniform_count * elem_size));
            a2aRecvBufs.emplace_back(
                tempBuffers.emplace(rccl_locs_vec[r], nranks * uniform_count * elem_size));
        }

        std::vector<size_t> packItems;

        for(const auto& info : intersections)
        {
            const auto& inBrick  = input.field.get_brick(info.inBrickIdx);
            const auto& outBrick = output.field.get_brick(info.outBrickIdx);
            if(inBrick.location == outBrick.location)
                continue;

            const int src_rank = rccl.get_rank(inBrick.location);
            const int dst_rank = rccl.get_rank(outBrick.location);

            auto packIdx
                = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                   inBrick.location,
                                                   info.intersection.lengths_and_batches(),
                                                   precision,
                                                   input.array_type,
                                                   input.buffers[info.inBrickIdx],
                                                   info.intersection.offset_in(inBrick.layout),
                                                   inBrick.layout.strides_and_distances(),
                                                   a2aSendBufs[src_rank],
                                                   dst_rank * uniform_count,
                                                   info.intersection.strides_and_distances(),
                                                   "pack for ncclAlltoAll"),
                                   deps_reading_input(info.inBrickIdx));
            multiPlan[packIdx]->group = itemGroup;
            packItems.push_back(packIdx);
        }

        // a2aSendBufs/a2aRecvBufs are already in RCCL-rank order, so
        // build the agents vector directly.
        std::vector<CommRCCLAllToAll::agent_t> agents(nranks);
        for(size_t r = 0; r < nranks; ++r)
        {
            agents[r].sendBuffer = a2aSendBufs[r];
            agents[r].recvBuffer = a2aRecvBufs[r];
        }

        auto rcclAllToAll = std::make_unique<CommRCCLAllToAll>(
            rccl, precision, input.array_type, uniform_count, std::move(agents));
        rcclAllToAll->group       = itemGroup;
        rcclAllToAll->description = "RCCL ncclAlltoAll";

        auto a2aIdx              = AddMultiPlanItem(std::move(rcclAllToAll), packItems);
        multiPlan[a2aIdx]->group = itemGroup;

        for(const auto& info : intersections)
        {
            const auto& inBrick  = input.field.get_brick(info.inBrickIdx);
            const auto& outBrick = output.field.get_brick(info.outBrickIdx);
            if(inBrick.location == outBrick.location)
                continue;

            const int src_rank = rccl.get_rank(inBrick.location);
            const int dst_rank = rccl.get_rank(outBrick.location);

            auto unpackIdx
                = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                   outBrick.location,
                                                   info.intersection.lengths_and_batches(),
                                                   precision,
                                                   input.array_type,
                                                   a2aRecvBufs[dst_rank],
                                                   src_rank * uniform_count,
                                                   info.intersection.strides_and_distances(),
                                                   output.buffers[info.outBrickIdx],
                                                   info.intersection.offset_in(outBrick.layout),
                                                   outBrick.layout.strides_and_distances(),
                                                   "unpack from ncclAlltoAll"),
                                   {a2aIdx});
            multiPlan[unpackIdx]->group = itemGroup;
            ret.push_back(unpackIdx);
        }
    }
    else
    {
        // grouped send/recv path (general case). every brick must live
        // on a location known to the RCCL communicator; rccl.get_rank()
        // called inside CommRCCLGrouped at execute time would throw
        // otherwise.
        auto validate_brick_location = [&](const rocfft_brick_t& brick, const char* which) {
            if(rccl_locs.count(brick.location) == 0)
                throw std::runtime_error(std::string("GlobalTransposeRCCL grouped: ") + which
                                         + " brick location " + brick.location.str()
                                         + " is not in the RCCL communicator");
        };
        for(const auto& brick : input.field.get_bricks())
            validate_brick_location(brick, "input");
        for(const auto& brick : output.field.get_bricks())
            validate_brick_location(brick, "output");

        auto rcclGrouped   = std::make_unique<CommRCCLGrouped>(rccl, precision, input.array_type);
        rcclGrouped->group = itemGroup;
        rcclGrouped->description = "RCCL grouped send/recv";

        std::vector<size_t> packItems;
        // unpack items that need to wait for the grouped send/recv to
        // complete, tracked separately so we don't wrongly add the RCCL
        // antecedent to same-device transposes already pushed to ret.
        std::vector<size_t> groupedUnpackItems;

        for(const auto& info : intersections)
        {
            const auto& inBrick  = input.field.get_brick(info.inBrickIdx);
            const auto& outBrick = output.field.get_brick(info.outBrickIdx);
            if(inBrick.location == outBrick.location)
                continue;
            const size_t count = info.intersection.logical_count();

            const auto pack = tempBuffers.emplace(inBrick.location, count * elem_size);
            const auto recv = tempBuffers.emplace(outBrick.location, count * elem_size);

            auto packIdx
                = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                   inBrick.location,
                                                   info.intersection.lengths_and_batches(),
                                                   precision,
                                                   input.array_type,
                                                   input.buffers[info.inBrickIdx],
                                                   info.intersection.offset_in(inBrick.layout),
                                                   inBrick.layout.strides_and_distances(),
                                                   pack,
                                                   0,
                                                   info.intersection.strides_and_distances(),
                                                   "pack brick for RCCL transpose"),
                                   deps_reading_input(info.inBrickIdx));
            multiPlan[packIdx]->group = itemGroup;
            packItems.push_back(packIdx);

            // send pack -> peer that owns outBrick; recv into recv buffer
            // from peer that owns inBrick. brick locations were validated
            // against the RCCL communicator above.
            rcclGrouped->AddTransfer<rccl_op::send>(
                outBrick.location, inBrick.location, pack, 0 /* offset */, count, local_comm_rank);
            rcclGrouped->AddTransfer<rccl_op::recv>(
                inBrick.location, outBrick.location, recv, 0 /* offset */, count, local_comm_rank);

            auto unpackIdx
                = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                   outBrick.location,
                                                   info.intersection.lengths_and_batches(),
                                                   precision,
                                                   input.array_type,
                                                   recv,
                                                   0,
                                                   info.intersection.strides_and_distances(),
                                                   output.buffers[info.outBrickIdx],
                                                   info.intersection.offset_in(outBrick.layout),
                                                   outBrick.layout.strides_and_distances(),
                                                   "unpack brick for RCCL transpose"),
                                   {}); // rcclIdx added as antecedent below
            multiPlan[unpackIdx]->group = itemGroup;
            ret.push_back(unpackIdx);
            groupedUnpackItems.push_back(unpackIdx);
        }

        if(rcclGrouped->HasTransfers())
        {
            auto rcclIdx              = AddMultiPlanItem(std::move(rcclGrouped), packItems);
            multiPlan[rcclIdx]->group = itemGroup;

            // every grouped unpack must wait for the ncclSend/ncclRecv
            // group to complete.
            for(auto unpackIdx : groupedUnpackItems)
                AddAntecedent(unpackIdx, rcclIdx);
        }
    }

    return ret;
}
#endif // ROCFFT_RCCL_ENABLE

void rocfft_plan_t::GlobalTranspose(size_t                     elem_size,
                                    const rocfft_field_t&      inField,
                                    const rocfft_field_t&      outField,
                                    std::vector<BufferPtr>&    input,
                                    std::vector<BufferPtr>&    output,
                                    const std::vector<size_t>& inputAntecedents,
                                    std::vector<size_t>&       outputItems,
                                    size_t                     transposeNumber)
{
    if(elem_size != element_size(precision, rocfft_array_type_complex_interleaved))
        throw std::invalid_argument("Invalid elem_size given to " + ROCFFT_CURRENT_FUNCTION);
    outputItems = GlobalTranspose(
        field_view_t(inField,
                     input,
                     rocfft_array_type_complex_interleaved,
                     precision,
                     "input_field_for_transpose_" + std::to_string(transposeNumber)),
        field_view_t(outField,
                     output,
                     rocfft_array_type_complex_interleaved,
                     precision,
                     "output_field_for_transpose_" + std::to_string(transposeNumber)),
        inputAntecedents);
}

std::vector<size_t> rocfft_plan_t::GlobalTransposeP2P(const field_view_t&        input,
                                                      const field_view_t&        output,
                                                      const std::vector<size_t>& antecedents)
{
    const auto elem_size = element_size(precision, input.array_type);

    const auto        local_comm_rank = desc.get_local_comm_rank();
    const std::string itemGroup
        = "p2p_transpose_from_" + input.group_name + "_into_" + output.group_name;
    std::vector<size_t> ret;

    // loop over each input brick, finding the intersection of it with
    // every output brick
    for(size_t inBrickIdx = 0; inBrickIdx < input.field.num_bricks(); ++inBrickIdx)
    {
        const auto& inBrick = input.field.get_brick(inBrickIdx);
        for(size_t outBrickIdx = 0; outBrickIdx < output.field.num_bricks(); ++outBrickIdx)
        {
            const auto& outBrick = output.field.get_brick(outBrickIdx);

            const auto intersection
                = data_set_t::make_contiguous_intersection_of(inBrick.layout, outBrick.layout);
            if(intersection.is_empty())
                continue;

            // pack data for communication
            const auto pack
                = tempBuffers.emplace(inBrick.location, intersection.logical_count() * elem_size);
            const auto recv
                = tempBuffers.emplace(outBrick.location, intersection.logical_count() * elem_size);
            std::vector<size_t> pack_dependencies;
            std::for_each(antecedents.begin(), antecedents.end(), [&](const size_t& item) {
                if(multiPlan[item]->WritesToBuffer(input.buffers[inBrickIdx]))
                    pack_dependencies.push_back(item);
            });
            auto packIdx              = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                            inBrick.location,
                                                            intersection.lengths_and_batches(),
                                                            precision,
                                                            input.array_type,
                                                            input.buffers[inBrickIdx],
                                                            intersection.offset_in(inBrick.layout),
                                                            inBrick.layout.strides_and_distances(),
                                                            pack,
                                                            0,
                                                            intersection.strides_and_distances(),
                                                            "pack brick for global transpose"),
                                            pack_dependencies);
            multiPlan[packIdx]->group = itemGroup;
            multiPlan[packIdx]->description
                = "pack " + std::to_string(inBrickIdx) + " + " + std::to_string(outBrickIdx);

            // send packed data
            auto sendOp = std::make_unique<CommPointToPoint>(local_comm_rank,
                                                             precision,
                                                             input.array_type,
                                                             intersection.logical_count(),
                                                             inBrick.location,
                                                             pack,
                                                             0,
                                                             outBrick.location,
                                                             recv,
                                                             0);

            auto sendIdx              = AddMultiPlanItem(std::move(sendOp), {packIdx});
            multiPlan[sendIdx]->group = itemGroup;
            multiPlan[sendIdx]->description
                = "send " + std::to_string(inBrickIdx) + " + " + std::to_string(outBrickIdx);

            std::vector<size_t> unpack_dependencies = {sendIdx};
            std::for_each(antecedents.begin(), antecedents.end(), [&](const size_t& item) {
                if(multiPlan[item]->ReadsFromBuffer(output.buffers[outBrickIdx]))
                    unpack_dependencies.push_back(item);
            });

            // unpack data on destination to output
            auto unpackIdx
                = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                   outBrick.location,
                                                   intersection.lengths_and_batches(),
                                                   precision,
                                                   output.array_type,
                                                   recv,
                                                   0,
                                                   intersection.strides_and_distances(),
                                                   output.buffers[outBrickIdx],
                                                   intersection.offset_in(outBrick.layout),
                                                   outBrick.layout.strides_and_distances(),
                                                   "unpack brick for global transpose"),
                                   unpack_dependencies);
            multiPlan[unpackIdx]->group = itemGroup;
            multiPlan[unpackIdx]->description
                = "unpack " + std::to_string(inBrickIdx) + " + " + std::to_string(outBrickIdx);
            ret.push_back(unpackIdx);
        }
    }
    return ret;
}

// Helper to compute disjoint sets of ranks that need to collectively
// communicate (e.g. during an all-to-all operation).  This
// information can be used to partition the global communicator into
// sub-communicators.
struct ConnectedRanks
{
    // Initialize parent array - each rank begins as its own parent
    ConnectedRanks(int comm_size)
        : parent(comm_size)
    {
        std::iota(parent.begin(), parent.end(), 0);
    }
    std::vector<int> parent;

    // Get the root parent of a rank
    int get_root(int rank)
    {
        // If rank is its own parent, that's the root.
        // Otherwise, follow the links until we get to the root
        if(parent[rank] != rank)
            parent[rank] = get_root(parent[rank]);
        return parent[rank];
    }

    // Add a connection between rankA and rankB
    void add_connection(int rankA, int rankB)
    {
        // A and B are now part of the same set, so give them the same
        // root
        auto rootA = get_root(rankA);
        auto rootB = get_root(rankB);
        if(rootA != rootB)
            parent[rootA] = parent[rootB];
    }

    // Get the set of ranks that's connected to a specified rank.
    // MPI requires that the ranks in a sub-communicator be listed in
    // the same order on all ranks in that sub-communicator, so a
    // std::set helps ensure this ordering.
    std::set<int> get_connected(int rank)
    {
        // Compress the paths in the parent array so that each rank
        // points to its root parent
        for(int i = 0; i < static_cast<int>(parent.size()); ++i)
        {
            parent[i] = get_root(i);
        }

        // Return ranks that have the same parent
        std::set<int> ret;
        for(int i = 0; i < static_cast<int>(parent.size()); ++i)
        {
            if(parent[i] == parent[rank])
                ret.insert(i);
        }
        return ret;
    }
};

std::vector<size_t> rocfft_plan_t::GlobalTransposeA2A(const field_view_t&        input,
                                                      const field_view_t&        output,
                                                      const std::vector<size_t>& antecedents)
{
    const auto        elem_size       = element_size(precision, input.array_type);
    const auto        local_comm_rank = desc.get_local_comm_rank();
    const auto        local_comm_size = desc.get_local_comm_size();
    const std::string itemGroup
        = "a2a_transpose_from_" + input.group_name + "_into_" + output.group_name;

    // for us to be attempting an AlltoAll, bricks send/received
    // from/to the local rank should be on only one device
    std::optional<int> local_send_device;
    std::optional<int> local_recv_device;

    // keep track of the things this rank will need to send/receive,
    // as we will be allocating a single buffer for each of
    // send+receive, and then sending/receiving to/from multiple
    // ranks into offsets of that buffer.
    size_t              cumulative_send_elems = 0;
    std::vector<size_t> send_offsets(local_comm_size);
    std::vector<size_t> send_counts(local_comm_size);
    size_t              cumulative_recv_elems = 0;
    std::vector<size_t> recv_offsets(local_comm_size);
    std::vector<size_t> recv_counts(local_comm_size);

    // pack operations before the all-to-all communication
    std::vector<size_t> pack_ops;
    // unpack operations after the all-to-all communication
    std::vector<size_t> unpack_ops;

    ConnectedRanks conn(local_comm_size);

    // loop over each input brick, finding the intersection of it with
    // every output brick
    for(size_t inBrickIdx = 0; inBrickIdx < input.field.num_bricks(); ++inBrickIdx)
    {
        const auto& inBrick = input.field.get_brick(inBrickIdx);
        const auto  inRank  = inBrick.location.comm_rank;
        for(size_t outBrickIdx = 0; outBrickIdx < output.field.num_bricks(); ++outBrickIdx)
        {
            const auto& outBrick = output.field.get_brick(outBrickIdx);
            const auto  outRank  = outBrick.location.comm_rank;

            const auto intersection
                = data_set_t::make_contiguous_intersection_of(inBrick.layout, outBrick.layout);
            if(intersection.is_empty())
                continue;

            conn.add_connection(inRank, outRank);

            const auto elems = intersection.logical_count();

            if(inRank == local_comm_rank)
            {
                // assert that all send bricks on this rank use the
                // same device
                if(local_send_device && *local_send_device != inBrick.location.device)
                    throw std::runtime_error("multiple devices for send during AlltoAll");
                local_send_device     = inBrick.location.device;
                send_offsets[outRank] = cumulative_send_elems;
                send_counts[outRank]  = elems;
                cumulative_send_elems += elems;
            }
            if(outRank == local_comm_rank)
            {
                if(local_recv_device && *local_recv_device != outBrick.location.device)
                    throw std::runtime_error("multiple devices for recv during AlltoAll");
                local_recv_device    = outBrick.location.device;
                recv_offsets[inRank] = cumulative_recv_elems;
                recv_counts[inRank]  = elems;
                cumulative_recv_elems += elems;
            }
        }
    }

    // ensure that we actually found send/recv devices
    if(!local_send_device)
        throw std::runtime_error("no local send device for all-to-all communication");
    if(!local_recv_device)
        throw std::runtime_error("no local recv device for all-to-all communication");

    // now we know how much we'll need to send/recv in total on this
    // rank.  allocate send/receive buffers.
    const auto send_buf = tempBuffers.emplace({local_comm_rank, *local_send_device},
                                              cumulative_send_elems * elem_size);
    const auto recv_buf = tempBuffers.emplace({local_comm_rank, *local_recv_device},
                                              cumulative_recv_elems * elem_size);

    // go over all the intersections of in/out bricks again, this
    // time packing/unpacking the data to/from the newly-allocated
    // send/recv buffers
    for(size_t inBrickIdx = 0; inBrickIdx < input.field.num_bricks(); ++inBrickIdx)
    {
        const auto& inBrick = input.field.get_brick(inBrickIdx);
        const auto  inRank  = inBrick.location.comm_rank;
        for(size_t outBrickIdx = 0; outBrickIdx < output.field.num_bricks(); ++outBrickIdx)
        {
            const auto& outBrick = output.field.get_brick(outBrickIdx);
            const auto  outRank  = outBrick.location.comm_rank;

            const auto intersection
                = data_set_t::make_contiguous_intersection_of(inBrick.layout, outBrick.layout);
            if(intersection.is_empty())
                continue;

            // this transpose will only actually run if inRank ==
            // local_comm_rank, but adding it to the plan so all
            // ranks see a consistent plan.
            //
            // if(inRank == local_comm_rank)
            {
                std::vector<size_t> pack_dependencies;
                std::for_each(antecedents.begin(), antecedents.end(), [&](const size_t& item) {
                    if(multiPlan[item]->WritesToBuffer(input.buffers[inBrickIdx]))
                        pack_dependencies.push_back(item);
                });
                auto pack_op
                    = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                       inBrick.location,
                                                       intersection.lengths_and_batches(),
                                                       precision,
                                                       input.array_type,
                                                       input.buffers[inBrickIdx],
                                                       intersection.offset_in(inBrick.layout),
                                                       inBrick.layout.strides_and_distances(),
                                                       send_buf,
                                                       send_offsets[outRank],
                                                       intersection.strides_and_distances(),
                                                       "pack brick for global transpose"),
                                       pack_dependencies);
                multiPlan[pack_op]->group = itemGroup;
                multiPlan[pack_op]->description
                    = "pack " + std::to_string(inBrickIdx) + " + " + std::to_string(outBrickIdx);

                pack_ops.push_back(pack_op);
            }
            // this transpose will only actually run if outRank ==
            // local_comm_rank, but adding it to the plan so all
            // ranks see a consistent plan
            //
            // if(outRank == local_comm_rank)
            {
                std::vector<size_t> unpack_dependencies;
                std::for_each(antecedents.begin(), antecedents.end(), [&](const size_t& item) {
                    if(multiPlan[item]->ReadsFromBuffer(output.buffers[outBrickIdx]))
                        unpack_dependencies.push_back(item);
                });
                auto unpack_op
                    = AddMultiPlanItem(transpose_brick(local_comm_rank,
                                                       outBrick.location,
                                                       intersection.lengths_and_batches(),
                                                       precision,
                                                       output.array_type,
                                                       recv_buf,
                                                       recv_offsets[inRank],
                                                       intersection.strides_and_distances(),
                                                       output.buffers[outBrickIdx],
                                                       intersection.offset_in(outBrick.layout),
                                                       outBrick.layout.strides_and_distances(),
                                                       "unpack brick for global transpose"),
                                       unpack_dependencies);
                multiPlan[unpack_op]->group = itemGroup;
                multiPlan[unpack_op]->description
                    = "unpack " + std::to_string(inBrickIdx) + " + " + std::to_string(outBrickIdx);
                unpack_ops.push_back(unpack_op);
            }
        }
    }

    // get the set of ranks that this rank needs to communicate with
    std::set<int> comm_ranks = conn.get_connected(local_comm_rank);

    // if the set of ranks we need to communicate with is a subset,
    // narrow the AllToAll to just that set
    std::optional<MPI_Comm_wrapper_t> subcomm;
#ifdef ROCFFT_MPI_ENABLE
    if(comm_ranks.size() < static_cast<size_t>(local_comm_size))
    {
        // go backwards through the ranks
        for(int i = local_comm_size - 1; i >= 0; --i)
        {
            if(comm_ranks.find(i) == comm_ranks.end())
            {
                send_counts.erase(send_counts.begin() + i);
                send_offsets.erase(send_offsets.begin() + i);
                recv_counts.erase(recv_counts.begin() + i);
                recv_offsets.erase(recv_offsets.begin() + i);
            }
        }

        // create a subcommunicator with this subset - preserve order
        // enforced by the std::set so that all ranks see the same
        // ordering
        std::vector<int> comm_ranks_vec;
        std::copy(comm_ranks.begin(), comm_ranks.end(), std::back_inserter(comm_ranks_vec));
        subcomm = make_subcommunicator(desc.mpi_comm, comm_ranks_vec);
    }
#endif

    // add the all-to-all op itself, which depends on pack ops
    auto alltoall_ptr = std::make_unique<CommAllToAll>(precision,
                                                       input.array_type,
                                                       send_offsets,
                                                       send_counts,
                                                       recv_offsets,
                                                       recv_counts,
                                                       send_buf,
                                                       recv_buf,
                                                       std::move(subcomm));

    auto alltoall_op                    = AddMultiPlanItem(std::move(alltoall_ptr), pack_ops);
    multiPlan[alltoall_op]->group       = itemGroup;
    multiPlan[alltoall_op]->description = "all-to-all communication";

    // update the unpack ops to depend on the all-to-all
    for(auto op : unpack_ops)
    {
        AddAntecedent(op, alltoall_op);
    }

    // subsequent operations can depend on the unpack ops
    return unpack_ops;
}

// geometry handling helpers for brick and field manipulation
inline std::array<int, 3> infer_grid_from_bricks(const std::vector<rocfft_brick_t>& bricks)
{
    std::set<size_t> xset, yset, zset;
    for(const auto& b : bricks)
    {
        const auto brick_lower = b.layout.lower();
        if(brick_lower.size() >= 1)
            xset.insert(brick_lower[0]);
        if(brick_lower.size() >= 2)
            yset.insert(brick_lower[1]);
        if(brick_lower.size() >= 3)
            zset.insert(brick_lower[2]);
    }
    int nx = std::max(1, static_cast<int>(xset.size()));
    int ny = std::max(1, static_cast<int>(yset.size()));
    int nz = std::max(1, static_cast<int>(zset.size()));
    return {nx, ny, nz};
}

// construct a pencil-decomposed field using a base shape
rocfft_field_t MakeFieldWithPencilSplit(const rocfft_field_t&      currentField,
                                        const std::vector<size_t>& lengthsWithBatch,
                                        const std::vector<int>&    split_axes,
                                        const std::vector<int>&    split_sizes)
{
    assert(split_axes.size() == 2 && split_sizes.size() == 2);

    int P = split_sizes[0], Q = split_sizes[1];
    int n_bricks = P * Q;

    std::vector<rocfft_brick_t> out_bricks;
    out_bricks.reserve(n_bricks);

    const int           ndim = static_cast<int>(lengthsWithBatch.size());
    std::vector<size_t> brick_lower(ndim), brick_upper(ndim), brick_strides(ndim);
    for(int i = 0; i < 2; ++i)
    {
        int ax = split_axes[i];
        int sz = split_sizes[i];
        if(ax < 0 || ax >= ndim)
            throw std::out_of_range("split_axes[" + std::to_string(i) + "] value "
                                    + std::to_string(ax)
                                    + " is out of range for ndim=" + std::to_string(ndim));
        if(sz <= 0 || static_cast<size_t>(sz) > lengthsWithBatch[ax])
            throw std::invalid_argument("split_sizes[" + std::to_string(i) + "] ("
                                        + std::to_string(sz)
                                        + ") must be positive and not exceed axis length ("
                                        + std::to_string(lengthsWithBatch[ax]) + ")");
    }

    // distribute location/device assignments round-robin
    for(int i = 0; i < n_bricks; ++i)
    {
        // compute 2D (p, q) indices for this brick
        int p = i / Q;
        int q = i % Q;

        // set bounds for each axis
        std::fill(brick_lower.begin(), brick_lower.end(), 0);
        std::copy(lengthsWithBatch.begin(), lengthsWithBatch.end(), brick_upper.begin());

        int axis_p = split_axes[0];
        int axis_q = split_axes[1];

        int len_p           = lengthsWithBatch[axis_p];
        int len_q           = lengthsWithBatch[axis_q];
        brick_lower[axis_p] = len_p * p / P;
        brick_upper[axis_p] = len_p * (p + 1) / P;
        brick_lower[axis_q] = len_q * q / Q;
        brick_upper[axis_q] = len_q * (q + 1) / Q;

        // contiguous strides
        int dist = 1;
        for(size_t s = 0; s < brick_strides.size(); ++s)
        {
            brick_strides[s] = dist;
            dist *= brick_upper[s] - brick_lower[s];
        }

        // assign device/rank in a round-robin fashion
        const auto& ref_brick = currentField.get_brick(i % currentField.num_bricks());
        out_bricks.emplace_back(brick_lower, brick_upper, brick_strides, ref_brick.location);
    }
    return rocfft_field_t{std::move(out_bricks)};
}

// get transpose plan structure
inline grid_layout grid_kind(const std::array<int, 3>& grid)
{
    const int n_ones = std::count(grid.begin(), grid.end(), 1);
    if(n_ones == 2)
        return grid_layout::slab;
    if(n_ones == 1)
        return grid_layout::pencil;
    if(n_ones == 0)
        return grid_layout::brick;
    return grid_layout::invalid;
}

inline transpose_type get_transpose_type(const std::array<int, 3>& from,
                                         const std::array<int, 3>& to)
{
    return std::make_pair(grid_kind(from), grid_kind(to));
}

inline std::string grid_layout_str(grid_layout l)
{
    switch(l)
    {
    case grid_layout::slab:
        return "slab";
    case grid_layout::pencil:
        return "pencil";
    case grid_layout::brick:
        return "brick";
    default:
        return "invalid";
    }
}

inline std::string transpose_type_str(transpose_type t)
{
    return grid_layout_str(t.first) + "_to_" + grid_layout_str(t.second);
}

// heuristic method to create a processor grid
std::pair<int, int> get_most_balanced_proc_pair(int prod, int limit_a, int limit_b)
{
    int best_a = -1, best_b = -1, min_diff = prod;
    for(int a = 1; a <= prod; ++a)
    {
        if(prod % a == 0)
        {
            int b = prod / a;
            if(a <= limit_a && b <= limit_b)
            {
                int diff = std::abs(a - b);
                if(diff < min_diff)
                {
                    best_a   = a;
                    best_b   = b;
                    min_diff = diff;
                }
            }
        }
    }
    if(best_a == -1 || best_b == -1)
    {
        throw std::runtime_error(
            "get_most_balanced_proc_pair: Cannot decompose prod=" + std::to_string(prod)
            + " within given limits: limit_a=" + std::to_string(limit_a)
            + ", limit_b=" + std::to_string(limit_b)
            + " (limit_a * limit_b = " + std::to_string(limit_a * limit_b) + ")");
    }
    return {best_a, best_b};
}

void get_transpose_plan(const std::array<int, 3>&        input_grid,
                        const std::array<int, 3>&        output_grid,
                        const std::array<size_t, 3>&     global_lengths,
                        std::vector<std::array<int, 3>>& transpose_plan,
                        std::vector<transpose_type>&     transpose_types)
{
    transpose_plan.clear();
    transpose_types.clear();

    int                          prod = input_grid[0] * input_grid[1] * input_grid[2];
    std::set<std::array<int, 3>> pencils;

    // for each axis, generate the pencil with 1 in that axis, as balanced as possible
    for(int pos = 0; pos < 3; ++pos)
    {
        // the two axes to split (not the pencil axis)
        int split_a = (pos + 1) % 3;
        int split_b = (pos + 2) % 3;

        // find the best factorization that does not exceed axis lengths
        auto [best_a, best_b]
            = get_most_balanced_proc_pair(prod,
                                          static_cast<int>(global_lengths[split_a]),
                                          static_cast<int>(global_lengths[split_b]));

        // assign axes explicitly to avoid confusion
        std::array<int, 3> grid = {0, 0, 0};
        grid[pos]               = 1; // Pencil axis
        grid[split_a]           = best_a; // First split axis
        grid[split_b]           = best_b; // Second split axis

        if((grid != input_grid) && (grid != output_grid))
            pencils.insert(grid); // direct insert, no duplicate check needed
    }

    // full transpose plan is: input -> [all pencils] -> output
    transpose_plan.push_back(input_grid);
    for(const auto& g : pencils)
        transpose_plan.push_back(g);
    transpose_plan.push_back(output_grid);

    // generate transpose type sequence as pairs of grid_layouts
    for(size_t i = 1; i < transpose_plan.size(); ++i)
        transpose_types.push_back(get_transpose_type(transpose_plan[i - 1], transpose_plan[i]));
}

template <io_data_label user_field_io_label>
rocfft_plan_t::embarrassingly_parallel_fft
    rocfft_plan_t::make_embarrassingly_parallel_fft_from_user_field(
        const std::set<size_t> fft_len_dims, bool prefer_in_place_if_possible)
{
    static_assert(user_field_io_label == io_data_label::INPUT
                  || user_field_io_label == io_data_label::OUTPUT);

    const auto embedded_io_field_view
        = make_user_field_view<user_field_io_label>().get_view_for_lengths(fft_len_dims);
    // If one of the fft length dimensions is the plan's innermost length dimensions,
    // the type of transform must match the plan's. Otherwise, sub-dimensional transforms
    // are always complex.
    const auto fft_type         = fft_len_dims.contains(0) ? transformType
                                                           : (dft_is_forward(transformType)
                                                                  ? rocfft_transform_type_complex_forward
                                                                  : rocfft_transform_type_complex_inverse);
    const auto other_array_type = dft_is_complex(fft_type)
                                      ? rocfft_array_type_complex_interleaved
                                      : (is_real_domain(fft_type, other(user_field_io_label))
                                             ? rocfft_array_type_real
                                             : rocfft_array_type_hermitian_interleaved);

    rocfft_result_placement placement_of_operations
        = prefer_in_place_if_possible ? rocfft_placement_inplace : rocfft_placement_notinplace;
    auto other_embedded_io_field
        = embedded_io_field_view.field.get_other_embarrassingly_parallel_io_field(
            other(user_field_io_label),
            fft_type,
            placement_of_operations,
            desc.innermost_length_is_odd(other(user_field_io_label)));
    if(!other_embedded_io_field && placement_of_operations == rocfft_placement_inplace)
    {
        // in-place cannot be done
        placement_of_operations = rocfft_placement_notinplace;
        other_embedded_io_field
            = embedded_io_field_view.field.get_other_embarrassingly_parallel_io_field(
                other(user_field_io_label),
                fft_type,
                placement_of_operations,
                desc.innermost_length_is_odd(other(user_field_io_label)));
    }
    if(!other_embedded_io_field)
    {
        throw std::logic_error(
            "Unexpected error (even with tentative out-of-place configuration) encountered in "
            + ROCFFT_CURRENT_FUNCTION);
    }
    std::vector<BufferPtr> other_buffers;
    if(placement_of_operations == rocfft_placement_inplace)
        other_buffers = embedded_io_field_view.buffers;
    else
    {
        other_buffers.reserve(other_embedded_io_field->num_bricks());
        for(const auto& brick : other_embedded_io_field->get_bricks())
        {
            other_buffers.emplace_back(tempBuffers.emplace(
                brick.location,
                brick.layout.buffer_element_count() * element_size(precision, other_array_type)));
        }
    }
    std::string group_name = to_str(other(user_field_io_label))
                             + "_field_for_embarrassingly_parallel_fft_along_len_dim";
    if(fft_len_dims.size() > 1)
        group_name += "s";
    for(auto dim : fft_len_dims)
        group_name += "_" + std::to_string(dim);

    field_view_t other_embedded_io_field_view(
        *other_embedded_io_field, other_buffers, other_array_type, precision, group_name);
    if constexpr(user_field_io_label == io_data_label::INPUT)
        return embarrassingly_parallel_fft(fft_type,
                                           placement_of_operations,
                                           precision,
                                           embedded_io_field_view,
                                           other_embedded_io_field_view);
    else
        return embarrassingly_parallel_fft(fft_type,
                                           placement_of_operations,
                                           precision,
                                           other_embedded_io_field_view,
                                           embedded_io_field_view);
}

template <io_data_label io>
rocfft_plan_t::field_view_t rocfft_plan_t::make_user_field_view() const
{
    static_assert(io == io_data_label::INPUT || io == io_data_label::OUTPUT);
    rocfft_field_t         field = desc.get_field_for(io);
    std::vector<BufferPtr> buffers;
    rocfft_array_type      array_type;
    std::string            group_name = "user_" + to_str(io) + "_field";
    if constexpr(io == io_data_label::INPUT)
    {
        buffers    = GatherUserBuffers(BufferPtr::user_input, field.get_bricks());
        array_type = desc.input_layout.get_array_type();
    }
    else
    {
        if(placement == rocfft_placement_inplace)
        {
            // If the plan is set for in-place operation (by the user): it matters to
            // reflect this within the buffers to be considered on output for proper
            // accounting of dependencies and to avoid considering buffers logically
            // different despite being actually identical at execution.
            buffers = GatherUserBuffers(BufferPtr::user_input, field.get_bricks());
        }
        else
            buffers = GatherUserBuffers(BufferPtr::user_output, field.get_bricks());
        array_type = desc.output_layout.get_array_type();
    }
    return field_view_t(field, buffers, array_type, this->precision, group_name);
}

rocfft_plan_t::field_view_t::field_view_t(const rocfft_field_t&         field_,
                                          const std::vector<BufferPtr>& buffers_,
                                          rocfft_array_type             array_type_,
                                          rocfft_precision              precision_,
                                          const std::string&            group_name_)
    : field(field_)
    , buffers(buffers_)
    , array_type(array_type_)
    , precision(precision_)
    , group_name(group_name_)
{
    if(buffers.size() != field.num_bricks())
        throw std::invalid_argument("Inconsistent number of buffers for the field given to "
                                    + ROCFFT_CURRENT_FUNCTION);
    for(size_t idx = 0; idx < field.num_bricks(); idx++)
    {
        if(field.get_brick(idx).layout.buffer_element_count() > 0 && !buffers[idx])
            throw std::invalid_argument(
                "Empty buffer " + std::to_string(idx)
                + " supposedly corresponding to non-empty brick detected in "
                + ROCFFT_CURRENT_FUNCTION);
    }
    switch(array_type)
    {
    case rocfft_array_type_real:
        [[fallthrough]];
    case rocfft_array_type_complex_interleaved:
        [[fallthrough]];
    case rocfft_array_type_hermitian_interleaved:
        // supported
        break;
    default:
        throw std::invalid_argument("Unsupported/Unknown array types given to "
                                    + ROCFFT_CURRENT_FUNCTION);
        break;
    }
    switch(precision)
    {
    case rocfft_precision_half:
        [[fallthrough]];
    case rocfft_precision_single:
        [[fallthrough]];
    case rocfft_precision_double:
        // supported
        break;
    default:
        throw std::invalid_argument("Unsupported/Unknown precision given to "
                                    + ROCFFT_CURRENT_FUNCTION);
        break;
    }
}

rocfft_plan_t::field_view_t
    rocfft_plan_t::field_view_t::get_view_for_lengths(const std::set<size_t>& len_dims) const
{
    std::vector<rocfft_brick_t> embedded_field_bricks;
    for(const auto& brick : field.get_bricks())
        embedded_field_bricks.emplace_back(brick.layout.get_data_set_for_len_axes(len_dims),
                                           brick.location);
    rocfft_field_t embedded_field(std::move(embedded_field_bricks));
    // Complex-conjugate symmetry relationships no longer hold upon re-interpretation into
    // a lower-dimensional data set
    const auto embedded_array_type
        = array_type == rocfft_array_type_hermitian_interleaved
                  && len_dims.size() < field.get_global_data_range().get_len_rank()
              ? rocfft_array_type_complex_interleaved
              : array_type;

    return field_view_t(embedded_field, buffers, embedded_array_type, precision, group_name);
}

rocfft_plan_t::field_view_t rocfft_plan_t::field_view_t::get_embedding_view() const
{
    if(std::none_of(field.get_bricks().begin(),
                    field.get_bricks().end(),
                    [](const rocfft_brick_t& brick) { return brick.layout.is_embedded(); }))
    {
        return *this;
    }
    std::vector<rocfft_brick_t> embedding_field_bricks;
    for(const auto& brick : field.get_bricks())
        embedding_field_bricks.emplace_back(brick.layout.get_embedding_data_set(), brick.location);
    // Complex-conjugate symmetry relationships no longer hold upon re-interpretation into
    // a higher-dimensional data set
    const auto embedding_array_type = array_type == rocfft_array_type_hermitian_interleaved
                                          ? rocfft_array_type_complex_interleaved
                                          : array_type;

    rocfft_field_t embedding_field(std::move(embedding_field_bricks));
    return field_view_t(embedding_field, buffers, embedding_array_type, precision, group_name);
}

#ifdef ROCFFT_RCCL_ENABLE
void rocfft_plan_t::InitRCCLCommunicator() noexcept
{
    // any failure here leaves rccl empty so the caller falls back to the P2P / A2A paths
    try
    {
        if(desc.inFields.empty() || desc.outFields.empty())
            return;

        const auto local_comm_rank = desc.get_local_comm_rank();
        const auto local_comm_size = desc.get_local_comm_size();

        std::set<int> local_devices;
        for(const auto& brick : desc.inFields.front().get_bricks())
        {
            if(brick.location.comm_rank == local_comm_rank)
                local_devices.insert(brick.location.device);
        }
        for(const auto& brick : desc.outFields.front().get_bricks())
        {
            if(brick.location.comm_rank == local_comm_rank)
                local_devices.insert(brick.location.device);
        }

        const bool env_disabled = (rocfft_getenv("ROCFFT_RCCL_DISABLE") == "1");

        if(local_comm_size == 1)
        {
            if(env_disabled)
                return;
            // single-process: include the device active at plan creation
            // so it always participates in the communicator
            local_devices.insert(rocfft_scoped_device::current_device());
            rccl = rocfft_rccl_comm_t::create(local_devices);
            return;
        }

#ifdef ROCFFT_MPI_ENABLE
        if(desc.comm_type != rocfft_comm_mpi || !desc.mpi_comm)
            return;

        MPI_Comm comm     = desc.mpi_comm;
        int      disabled = env_disabled ? 1 : 0;
        if(MPI_Allreduce(MPI_IN_PLACE, &disabled, 1, MPI_INT, MPI_MAX, comm) != MPI_SUCCESS)
            return;
        if(disabled)
            return;

        // phase 1: every rank's bricks must use exactly one device
        // (extra unused GPUs on the rank are ignored). this allgather
        // is the collective gate so no rank enters ncclCommInitRank alone.
        int              local_n = static_cast<int>(local_devices.size());
        std::vector<int> all_n(static_cast<size_t>(local_comm_size));
        if(MPI_Allgather(&local_n, 1, MPI_INT, all_n.data(), 1, MPI_INT, comm) != MPI_SUCCESS)
            return;
        if(std::any_of(all_n.begin(), all_n.end(), [](int n) { return n != 1; }))
            return;

        const int        local_dev = *local_devices.begin();
        std::vector<int> all_dev(static_cast<size_t>(local_comm_size));
        if(MPI_Allgather(&local_dev, 1, MPI_INT, all_dev.data(), 1, MPI_INT, comm) != MPI_SUCCESS)
            return;

        std::set<rocfft_location_t> comm_locations;
        for(int r = 0; r < local_comm_size; ++r)
            comm_locations.emplace(r, all_dev[static_cast<size_t>(r)]);

        rccl = rocfft_rccl_comm_t::create(comm, local_comm_rank, comm_locations);
#endif
    }
    catch(const std::exception& e)
    {
        rccl = {};
        if(LOG_PLAN_ENABLED())
            *LogSingleton::GetInstance().GetPlanOS()
                << "InitRCCLCommunicator failed, proceeding without RCCL: " << e.what()
                << std::endl;
    }
    catch(...)
    {
        rccl = {};
        if(LOG_PLAN_ENABLED())
            *LogSingleton::GetInstance().GetPlanOS()
                << "InitRCCLCommunicator failed with unknown exception, proceeding without RCCL"
                << std::endl;
    }
}
#endif

void rocfft_plan_t::discard_failed_multi_device_plan(const std::string& calling_func,
                                                     const char*        except_what)
{
    if(LOG_TRACE_ENABLED())
    {
        if(except_what)
            (*LogSingleton::GetInstance().GetTraceOS())
                << "Exception caught in " << calling_func << "\nDetails:\n\t" << except_what
                << std::endl;
        else
            (*LogSingleton::GetInstance().GetTraceOS())
                << "Unknown exception caught in " << calling_func << std::endl;
    }
    // discard any partial state created before the throw
    multiPlan.clear();
    multiPlanAntecedents.clear();
    tempBuffers.clear();
}

bool rocfft_plan_t::BuildOptMultiDevicePlan()
try
{
    // keep track of how many transposes we've done so we can log
    // distinct messages about each one
    size_t transposeNumber = 0;

    // currently, can only optimize c2c
    if(transformType != rocfft_transform_type_complex_forward
       && transformType != rocfft_transform_type_complex_inverse)
        return false;

    // must be out-of-place so that we don't have to worry about
    // overwriting an input before everything's done reading
    if(placement == rocfft_placement_inplace)
        return false;

    // input/output Fields must not be empty
    if(desc.inFields.empty() || desc.outFields.empty())
        return false;

    // This path transforms in each brick's own layout and stores the results in
    // temp buffers sized only for a packed layout, so it can only handle bricks
    // whose data is packed contiguously.
    auto all_bricks_contiguous = [](const std::vector<rocfft_field_t>& fields) {
        return std::all_of(fields.begin(), fields.end(), [](const rocfft_field_t& field) {
            const auto& bricks = field.get_bricks();
            return std::all_of(bricks.begin(), bricks.end(), [](const rocfft_brick_t& brick) {
                return brick.layout.is_contiguous();
            });
        });
    };
    if(!all_bricks_contiguous(desc.inFields) || !all_bricks_contiguous(desc.outFields))
        return false;

    // work out what FFT dimensions are already contiguous in the fields
    std::vector<size_t> contiguousInputDims;
    std::vector<size_t> contiguousOutputDims;
    std::vector<size_t> nonContiguousDims;
    const auto          input_lengths = desc.input_layout.lengths();
    for(size_t dimIdx = 0; dimIdx < desc.rank(); ++dimIdx)
    {
        if(!DimensionSplitInField(input_lengths[dimIdx], dimIdx, desc.inFields.front()))
            contiguousInputDims.push_back(dimIdx);
        else if(!DimensionSplitInField(input_lengths[dimIdx], dimIdx, desc.outFields.front()))
            contiguousOutputDims.push_back(dimIdx);
        else
            nonContiguousDims.push_back(dimIdx);
    }

    // can optimize if at least one FFT dim is contiguous in input and output
    if(contiguousInputDims.empty() || contiguousOutputDims.empty())
        return false;

    const auto elem_size = element_size(precision, desc.input_layout.get_array_type());

    // Past this point any failure must throw (not return false) so that mutated plan's
    // members are cleared (in a catch block) before attempting an alternative strategy.

    // transform contiguous input dims

    // gather up input pointers and allocate temp storage for
    // FFTed contiguous input dims (since we don't want to
    // overwrite input)
    std::vector<BufferPtr> inputBufs
        = GatherUserBuffers(BufferPtr::user_input, desc.inFields.front().get_bricks());
    std::vector<BufferPtr> inputFFTBufs;
    inputBufs.reserve(desc.inFields.front().num_bricks());
    inputFFTBufs.reserve(desc.inFields.front().num_bricks());
    for(size_t inBrickIdx = 0; inBrickIdx < desc.inFields.front().num_bricks(); ++inBrickIdx)
    {
        const auto& inBrick = desc.inFields.front().get_brick(inBrickIdx);
        inputFFTBufs.emplace_back(
            tempBuffers.emplace(inBrick.location, inBrick.layout.logical_count() * elem_size));
    }

    std::vector<BufferPtr> outputBufs
        = GatherUserBuffers(BufferPtr::user_output, desc.outFields.front().get_bricks());

    // plan FFTs along already contiguous dimensions
    std::vector<size_t> inputFFTItems;
    // first FFT needs to apply user-specified load callback
    C2CField(desc.inFields.front(),
             contiguousInputDims,
             inputBufs,
             inputFFTBufs,
             desc.loadOps,
             std::nullopt,
             {},
             inputFFTItems);

    auto lengthsWithBatch = input_lengths;
    lengthsWithBatch.push_back(desc.batch());

    // track which dimensions have already been FFTed
    std::vector<int> fft_done(desc.rank(), 0);
    for(auto d : contiguousInputDims)
        fft_done[d] = 1;

    // get processor grid from bricks for input and output
    std::array<int, 3> in_grid  = infer_grid_from_bricks(desc.inFields[0].get_bricks());
    std::array<int, 3> out_grid = infer_grid_from_bricks(desc.outFields[0].get_bricks());

    // count number of split dims in input and output grids
    const int num_split_dims_in
        = std::count_if(in_grid.begin(), in_grid.end(), [](int n) { return n > 1; });
    const int num_split_dims_out
        = std::count_if(out_grid.begin(), out_grid.end(), [](int n) { return n > 1; });

    // get transpose grids sequence for pencil and brick decompositions, from input to output
    std::vector<std::array<int, 3>> grids_sequence;
    std::vector<transpose_type>     transpose_sequence;

    bool pencil_to_pencil = false;
    // plan transposition steps
    if(num_split_dims_in >= 2 && num_split_dims_out >= 2 && desc.rank() == 3)
    {
        get_transpose_plan(in_grid,
                           out_grid,
                           {input_lengths[0], input_lengths[1], input_lengths[2]},
                           grids_sequence,
                           transpose_sequence);

        pencil_to_pencil = std::all_of(
            transpose_sequence.begin(), transpose_sequence.end(), [](transpose_type t) {
                return t == std::make_pair(grid_layout::pencil, grid_layout::pencil);
            });
    }

    rocfft_field_t         currentField       = desc.inFields.front();
    std::vector<BufferPtr> currentBufs        = inputFFTBufs;
    std::vector<size_t>    currentAntecedents = inputFFTItems;

    // using MPI sub-communicators for optimized pencil-to-pencil
    if(pencil_to_pencil)
    {
        // plan global transposes and local FFTs
        for(size_t i = 0; i < transpose_sequence.size(); ++i)
        {
            // get next grid, note that transpose_sequence size is one less than grids_sequence
            std::array<int, 3> grid = grids_sequence[i + 1];

            // find pencil_axis (where grid==1), and split axes (where grid > 1)
            int              pencil_axis;
            std::vector<int> split_axes;
            std::vector<int> split_sizes;
            for(size_t d = 0; d < grid.size(); ++d)
            {
                if(grid[d] == 1)
                    pencil_axis = d;
                else
                {
                    split_axes.push_back(d);
                    split_sizes.push_back(grid[d]);
                }
            }

            // if this axis is already done, move to the next one
            if(fft_done[pencil_axis])
                continue;

            // create the next field by splitting using a heuristic approach
            bool           writeToUserOutput = i == transpose_sequence.size() - 1;
            rocfft_field_t nextField
                = writeToUserOutput ? desc.outFields.front()
                                    : MakeFieldWithPencilSplit(
                                        currentField, lengthsWithBatch, split_axes, split_sizes);

            // allocate temp buffers for nextField, though we only
            // need to do this if we're in the middle of the
            // transpose sequence (last one will write to output, not
            // temp)
            std::vector<BufferPtr> tempBufs(nextField.num_bricks());

            if(!writeToUserOutput)
            {
                for(size_t b = 0; b < nextField.num_bricks(); ++b)
                {
                    tempBufs[b] = tempBuffers.emplace(nextField.get_brick(b).location,
                                                      nextField.get_brick(b).layout.logical_count()
                                                          * elem_size);
                }
            }

            // plan transpose from currentField to nextField
            std::vector<size_t> transposeItems;
            GlobalTranspose(elem_size,
                            currentField,
                            nextField,
                            currentBufs,
                            writeToUserOutput ? outputBufs : tempBufs,
                            currentAntecedents,
                            transposeItems,
                            transposeNumber++);

            currentField       = nextField;
            currentBufs        = tempBufs;
            currentAntecedents = transposeItems;

            // once data is transposed, plan intermediate FFT

            // user output needs to apply store operations
            std::vector<size_t> fftItems;
            C2CField(currentField,
                     {static_cast<size_t>(pencil_axis)},
                     writeToUserOutput ? outputBufs : currentBufs,
                     writeToUserOutput ? outputBufs : currentBufs,
                     std::nullopt,
                     writeToUserOutput ? std::optional<StoreOps>{desc.storeOps} : std::nullopt,
                     currentAntecedents,
                     fftItems);
            fft_done[pencil_axis] = 1;
            currentAntecedents    = fftItems;
        }
    }
    // default general decomposition without sub-communicators
    else
    {
        // transpose non-contiguous dims to be contiguous and
        // transform them too
        std::vector<BufferPtr>        transposeInputBufs = inputFFTBufs;
        std::vector<BufferPtr>        transposeOutputBufs;
        auto                          transposeInputAntecedents = inputFFTItems;
        std::vector<size_t>           midFFTItems               = inputFFTItems;
        std::optional<rocfft_field_t> transposedField;

        for(auto dimIdx : nonContiguousDims)
        {
            // transpose so this dim is contiguous
            transposedField
                = MakeFieldDimContiguous(desc.inFields.front(), lengthsWithBatch, dimIdx);

            // allocate bricks to store the transposed data
            for(const auto& b : transposedField->get_bricks())
            {
                transposeOutputBufs.emplace_back(
                    tempBuffers.emplace(b.location, b.layout.logical_count() * elem_size));
            }

            std::vector<size_t> transposeItems;
            GlobalTranspose(elem_size,
                            desc.inFields.front(),
                            *transposedField,
                            transposeInputBufs,
                            transposeOutputBufs,
                            transposeInputAntecedents,
                            transposeItems,
                            transposeNumber++);

            // now dimIdx dimension is contiguous on all bricks
            midFFTItems.clear();
            // load ops were already applied by the contiguousInputDims FFT
            C2CField(*transposedField,
                     {dimIdx},
                     transposeOutputBufs,
                     transposeOutputBufs,
                     std::nullopt,
                     std::nullopt,
                     transposeItems,
                     midFFTItems);

            // next iteration of loop will depend on these fft items and
            // work on the output we just produced
            transposeInputAntecedents = midFFTItems;
            transposeInputBufs        = transposeOutputBufs;
            transposeOutputBufs.clear();
        }

        // transpose data to output layout and transform along remaining dimensions
        std::vector<size_t> finalTransposeItems;
        std::vector<size_t> finalFFTItems;
        GlobalTranspose(elem_size,
                        !transposedField ? desc.inFields.front() : *transposedField,
                        desc.outFields.front(),
                        transposeInputBufs,
                        outputBufs,
                        midFFTItems,
                        finalTransposeItems,
                        transposeNumber++);
        // apply store operations to last dimension
        C2CField(desc.outFields.front(),
                 contiguousOutputDims,
                 outputBufs,
                 outputBufs,
                 std::nullopt,
                 desc.storeOps,
                 finalTransposeItems,
                 finalFFTItems);
    }

    return true;
}
catch(const std::exception& e)
{
    discard_failed_multi_device_plan(ROCFFT_CURRENT_FUNCTION, e.what());
    return false;
}
catch(...)
{
    discard_failed_multi_device_plan(ROCFFT_CURRENT_FUNCTION, nullptr);
    return false;
}

bool rocfft_plan_t::BuildMultiDevicePlan()
try
{
    // Code path restricted to configurations distributing data sets on
    // input or output
    if(desc.expected_undistributed_location_for(io_data_label::INPUT)
       && desc.expected_undistributed_location_for(io_data_label::OUTPUT))
    {
        return false;
    }

    // desc.{in,out}Fields.size() == 1 guaranteed given validation checks
    const auto& ifield = desc.get_field_for(io_data_label::INPUT);
    const auto& ofield = desc.get_field_for(io_data_label::OUTPUT);

    // Figure out which length axes to compute on input/output
    const auto& full_axes_on_input  = ifield.get_undistributed_length_dimensions();
    const auto& full_axes_on_output = ofield.get_undistributed_length_dimensions();
    // Define the length axes to be computed on input and the axes to be computes on output
    // and find out which axes need an intermediary field (e.g., pencil decompositions on I/O)
    std::set<size_t> partial_axes, axes_computed_on_input, axes_computed_on_output;
    for(size_t dim = 0; dim < desc.rank(); dim++)
    {
        const auto axis_is_full_on_input  = full_axes_on_input.contains(dim);
        const auto axis_is_full_on_output = full_axes_on_output.contains(dim);
        // Note: the innermost length *must* be full on input (resp. output) for
        // forward (resp. inverse) real transforms
        if(dim == 0 && dft_is_real(transformType))
        {
            if((dft_is_forward(transformType) && !axis_is_full_on_input)
               || (dft_is_inverse(transformType) && !axis_is_full_on_output))
                return false;

            if(dft_is_forward(transformType))
                axes_computed_on_input.insert(dim);
            else
                axes_computed_on_output.insert(dim);
            continue;
        }

        if(!axis_is_full_on_input && !axis_is_full_on_output)
        {
            partial_axes.insert(dim);
            continue;
        }
        // Prefer computing length axis on input if possible so long as
        // some work is also guaranteed on output.
        if(axis_is_full_on_input && (!axis_is_full_on_output || !axes_computed_on_output.empty()))
        {
            axes_computed_on_input.insert(dim);
        }
        else
        {
            // axis_is_full_on_output == true given above checks
            axes_computed_on_output.insert(dim);
        }
    }

    // We need at least one length axis to compute on input and another one
    // on output at the moment.
    // TODO: transpose from I/O to adhoc views otherwise
    if(axes_computed_on_input.empty() || axes_computed_on_output.empty())
        return false;

    if(!partial_axes.empty())
    {
        // Support for pencil decompositions to be added later on
        return false;
    }

    // The desired multi-device transform is tackled via a sequence of successive
    // lower-dimensional transforms & transpositions that creates a sequence of field
    // views from the input field view to the output field view.
    // - For complex transforms, the type of the successive lower-dimensional transforms
    //   is identical to the requested (plan's) type of transform.
    // - For real transforms, the lower-dimensional transform handling the innermost
    //   (0th) length dimension must be identical to the requested (plan's) type of
    //   transform, i.e., real, and handled first (resp. last) for forward (resp.
    //   inverse) transforms. All other lower-dimensional transforms are forward
    //   (resp. inverse) *complex* transforms.

    // Two lower-dimensional embarrassingly-parallel FFTs are in the sequence unless there
    // are some partial length axes on input *and* output (e.g., pencil decompositions).
    std::list<embarrassingly_parallel_fft> sequence_of_sub_ffts;

    // In-place operations in output views are always acceptable as data is meant to be written
    // therein anyways
    const auto& last_op = sequence_of_sub_ffts.emplace_back(
        make_embarrassingly_parallel_fft_from_user_field<io_data_label::OUTPUT>(
            axes_computed_on_output, true /* = prefer_in_place_if_possible*/));
    // Prefer in-place operations in input buffers if (both must be true)
    // 1. the plan is itself configured in-place (i.e., user allows us to overwrite input data);
    // 2. the input buffers of the subsequent embarrassingly-parallel FFT are *not* the user's input buffers.
    const bool prefer_inplace_on_input_field
        = placement == rocfft_placement_inplace
          && (!partial_axes.empty()
              || std::all_of(
                  last_op.input.buffers.begin(), last_op.input.buffers.end(), [](const auto& tmp) {
                      return tmp.ptr_type() != BufferPtr::PTR_USER_IN;
                  }));
    sequence_of_sub_ffts.emplace_front(
        make_embarrassingly_parallel_fft_from_user_field<io_data_label::INPUT>(
            axes_computed_on_input, prefer_inplace_on_input_field));
    //if(!partial_axes.empty())
    //{
    //    const auto embedded_intermediary_view
    //        = make_intermediary_field_view(
    //              sequence_of_sub_ffts.front().output.get_embedding_view(),
    //              sequence_of_sub_ffts.back().input.get_embedding_view(),
    //              partial_axes)
    //              .get_view_for_lengths(partial_axes);
    //    // Intermediary view is always complex and internally-defined: in-place is always possible
    //    sequence_of_sub_ffts.insert(
    //        std::next(sequence_of_sub_ffts.begin()),
    //        embarrassingly_parallel_fft(dft_is_forward(transformType)
    //                                        ? rocfft_transform_type_complex_forward
    //                                        : rocfft_transform_type_complex_inverse,
    //                                    rocfft_placement_inplace,
    //                                    precision,
    //                                    embedded_intermediary_view,
    //                                    embedded_intermediary_view));
    //}

    // add load/store callbacks to the relevant embarrassingly-parallel FFTs
    sequence_of_sub_ffts.front().set_load_ops(desc.loadOps);
    sequence_of_sub_ffts.back().set_store_ops(desc.storeOps);

    // Create items for the sequence of embarrassingly-parallel FFTs and global transpositions
    const field_view_t* current_field_view = &sequence_of_sub_ffts.front().input;
    std::vector<size_t> antecedents;
    for(const auto& operation : sequence_of_sub_ffts)
    {
        const auto current_embedding  = current_field_view->get_embedding_view();
        const auto op_input_embedding = operation.input.get_embedding_view();
        if(op_input_embedding != current_embedding)
        {
            // Transposition of field views required before the next
            // embarrassingly-parallel FFTs
            const auto tmp = GlobalTranspose(current_embedding, op_input_embedding, antecedents);
            std::copy(tmp.begin(), tmp.end(), std::back_inserter(antecedents));
        }

        // embarrassingly-parallel FFTs
        const auto tmp = create_plan_items_for(operation, antecedents);
        std::copy(tmp.begin(), tmp.end(), std::back_inserter(antecedents));

        // Output field view of the latter becomes "current" for the subsequent step(s).
        current_field_view = &operation.output;
    }

    return true;
}
catch(const std::exception& e)
{
    discard_failed_multi_device_plan(ROCFFT_CURRENT_FUNCTION, e.what());
    return false;
}
catch(...)
{
    discard_failed_multi_device_plan(ROCFFT_CURRENT_FUNCTION, nullptr);
    return false;
}

bool rocfft_plan_t::BuildEmbarrassinglyParallelPlan()
try
{
    // Reject single-device usage (and imitations thereof)
    // TODO: relax this condition when execution items are
    // unified for multi-device and single-device plans
    if(desc.has_undistributed_io_on_current_location())
        return false;

    // length axes must be undistributed for both input and output
    if(!desc.get_field_for(io_data_label::INPUT).has_undistributed_length_axes()
       || !desc.get_field_for(io_data_label::OUTPUT).has_undistributed_length_axes())
        return false;

    const auto input_view  = make_user_field_view<io_data_label::INPUT>();
    const auto output_view = make_user_field_view<io_data_label::OUTPUT>();

    // reorder output bricks to match input order
    auto paired_bricks  = output_view.field.get_bricks();
    auto paired_buffers = output_view.buffers;
    for(size_t in_idx = 0; in_idx < input_view.field.num_bricks(); in_idx++)
    {
        const auto& ibrick  = input_view.field.get_brick(in_idx);
        size_t      out_idx = in_idx;
        for(; out_idx < paired_bricks.size(); out_idx++)
        {
            const auto& obrick = paired_bricks[out_idx];
            // length axes are full on both sides, so equal batch ranges mean equal transforms
            if(obrick.location == ibrick.location
               && obrick.layout.has_same_batch_range_as(ibrick.layout)
               && (placement != rocfft_placement_inplace
                   || paired_buffers[out_idx] == input_view.buffers[in_idx]))
                break;
        }
        if(out_idx == paired_bricks.size())
            return false;
        std::swap(paired_bricks[in_idx], paired_bricks[out_idx]);
        std::swap(paired_buffers[in_idx], paired_buffers[out_idx]);
    }
    // unpaired output bricks can only be empty
    paired_bricks.erase(paired_bricks.begin() + input_view.field.num_bricks(), paired_bricks.end());
    paired_buffers.erase(paired_buffers.begin() + input_view.field.num_bricks(),
                         paired_buffers.end());

    embarrassingly_parallel_fft fft(transformType,
                                    placement,
                                    precision,
                                    input_view,
                                    field_view_t(rocfft_field_t(std::move(paired_bricks)),
                                                 paired_buffers,
                                                 output_view.array_type,
                                                 precision,
                                                 output_view.group_name));
    fft.set_load_ops(desc.loadOps);
    fft.set_store_ops(desc.storeOps);
    create_plan_items_for(fft, {});
    return true;
}
catch(const std::exception& e)
{
    discard_failed_multi_device_plan(ROCFFT_CURRENT_FUNCTION, e.what());
    return false;
}
catch(...)
{
    discard_failed_multi_device_plan(ROCFFT_CURRENT_FUNCTION, nullptr);
    return false;
}

// All-gather all of the brick parameters for a given field.
#ifdef ROCFFT_MPI_ENABLE
rocfft_status
    rocfft_plan_description_t::allgather_brick_params_lus_mpi(rocfft_field_t& field,
                                                              const size_t    global_brick_length)
{
    if(comm_type == rocfft_comm_none)
        return rocfft_status_success;
    if(!mpi_comm)
    {
        // If the comm type is MPI, but the comm pointer is null, then return an error.
        return rocfft_status_failure;
    }

    auto rcmpi = MPI_SUCCESS;

    // TODO: make async.

    // First, compute the number of bricks per field.
    std::vector<int>                                 global_brick_count(get_local_comm_size());
    typeof(decltype(global_brick_count)::value_type) local_brick_count = field.bricks.size();
    {
        // OpenMPI has a runtime error if this is const, so make sure it isn't.
        static_assert(!std::is_const_v<typeof(local_brick_count)>);
        rcmpi = MPI_Allgather(&local_brick_count,
                              1,
                              type_to_mpi_type<typeof(local_brick_count)>(),
                              global_brick_count.data(),
                              1,
                              type_to_mpi_type<typeof(decltype(global_brick_count)::value_type)>(),
                              mpi_comm);
        if(rcmpi != MPI_SUCCESS)
        {
            throw std::runtime_error("MPI_Allgather failed: " + std::to_string(rcmpi));
        }
    }

    // We need the displacments (as an int[]) for MPI_Allgatherv:
    typeof(global_brick_count) displacements(get_local_comm_size());
    displacements[0] = 0;
    std::partial_sum(
        global_brick_count.begin(), global_brick_count.end() - 1, displacements.begin() + 1);
    const auto scalar_displacements = displacements;
    for(auto& val : displacements)
    {
        val *= global_brick_length;
    }

    // Total number of bricks on all ranks for this field:
    const auto num_global_bricks = std::accumulate(
        global_brick_count.begin(), global_brick_count.end(), static_cast<size_t>(0));

    std::vector<size_t> global_lowers(num_global_bricks * global_brick_length);
    std::vector<size_t> global_uppers(num_global_bricks * global_brick_length);
    std::vector<size_t> global_strides(num_global_bricks * global_brick_length);
    std::vector<decltype(rocfft_location_t::device)>    global_devices(num_global_bricks);
    std::vector<decltype(rocfft_location_t::comm_rank)> global_comm_ranks(num_global_bricks);

    // Make a contiguous copy for the MPI routine:
    decltype(global_lowers)     local_lowers;
    decltype(global_uppers)     local_uppers;
    decltype(global_strides)    local_strides;
    decltype(global_devices)    local_devices;
    decltype(global_comm_ranks) local_comm_ranks;
    local_lowers.reserve(local_brick_count * global_brick_length);
    local_uppers.reserve(local_brick_count * global_brick_length);
    local_strides.reserve(local_brick_count * global_brick_length);
    for(const auto& brick : field.bricks)
    {
        static_assert(std::is_same_v<decltype(brick.layout.lower())::value_type,
                                     decltype(local_lowers)::value_type>);
        static_assert(std::is_same_v<decltype(brick.layout.upper())::value_type,
                                     decltype(local_uppers)::value_type>);
        static_assert(std::is_same_v<decltype(brick.layout.strides_and_distances())::value_type,
                                     decltype(local_strides)::value_type>);
        for(auto v : brick.layout.lower())
        {
            local_lowers.push_back(v);
        }
        for(auto v : brick.layout.upper())
        {
            local_uppers.push_back(v);
        }
        for(auto v : brick.layout.strides_and_distances())
        {
            local_strides.push_back(v);
        }
        local_devices.push_back(brick.location.device);
        local_comm_ranks.push_back(brick.location.comm_rank);
    }

    auto recvcount = global_brick_count;
    for(auto& val : recvcount)
    {
        val *= global_brick_length;
    }

    // The receive count must be an integer type:
    static_assert(std::is_same_v<std::underlying_type<typeof(decltype(recvcount)::value_type)>,
                                 std::underlying_type<int>>);

    // We must send and receive the same type:
    static_assert(
        std::is_same_v<std::underlying_type<typeof(decltype(local_lowers)::value_type)>,
                       std::underlying_type<typeof(decltype(global_lowers)::value_type)>>);
    rcmpi = MPI_Allgatherv(local_lowers.data(),
                           recvcount[get_local_comm_rank()],
                           type_to_mpi_type<typeof(decltype(local_lowers)::value_type)>(),
                           global_lowers.data(),
                           recvcount.data(),
                           displacements.data(),
                           type_to_mpi_type<typeof(decltype(global_lowers)::value_type)>(),
                           mpi_comm);
    if(rcmpi != MPI_SUCCESS)
    {
        throw std::runtime_error("MPI_Allgatherv failed: " + std::to_string(rcmpi));
    }

    // We must send and receive the same type:
    static_assert(
        std::is_same_v<std::underlying_type<typeof(decltype(local_uppers)::value_type)>,
                       std::underlying_type<typeof(decltype(global_uppers)::value_type)>>);
    rcmpi = MPI_Allgatherv(local_uppers.data(),
                           recvcount[get_local_comm_rank()],
                           type_to_mpi_type<typeof(decltype(local_uppers)::value_type)>(),
                           global_uppers.data(),
                           recvcount.data(),
                           displacements.data(),
                           type_to_mpi_type<typeof(decltype(global_uppers)::value_type)>(),
                           mpi_comm);
    if(rcmpi != MPI_SUCCESS)
    {
        throw std::runtime_error("MPI_Allgatherv failed: " + std::to_string(rcmpi));
    }

    // We must send and receive the same type:
    static_assert(
        std::is_same_v<std::underlying_type<typeof(decltype(local_strides)::value_type)>,
                       std::underlying_type<typeof(decltype(global_strides)::value_type)>>);
    rcmpi = MPI_Allgatherv(local_strides.data(),
                           recvcount[get_local_comm_rank()],
                           type_to_mpi_type<typeof(decltype(local_strides)::value_type)>(),
                           global_strides.data(),
                           recvcount.data(),
                           displacements.data(),
                           type_to_mpi_type<typeof(decltype(global_strides)::value_type)>(),
                           mpi_comm);
    if(rcmpi != MPI_SUCCESS)
    {
        throw std::runtime_error("MPI_Allgatherv failed: " + std::to_string(rcmpi));
    }

    // We must send and receive the same type:
    static_assert(
        std::is_same_v<std::underlying_type<typeof(decltype(local_devices)::value_type)>,
                       std::underlying_type<typeof(decltype(global_devices)::value_type)>>);
    rcmpi = MPI_Allgatherv(local_devices.data(),
                           global_brick_count[get_local_comm_rank()],
                           type_to_mpi_type<typeof(decltype(local_devices)::value_type)>(),
                           global_devices.data(),
                           global_brick_count.data(),
                           scalar_displacements.data(),
                           type_to_mpi_type<typeof(decltype(global_devices)::value_type)>(),
                           mpi_comm);
    if(rcmpi != MPI_SUCCESS)
    {
        throw std::runtime_error("MPI_Allgatherv failed: " + std::to_string(rcmpi));
    }

    // We must send and receive the same type:
    static_assert(
        std::is_same_v<std::underlying_type<typeof(decltype(local_comm_ranks)::value_type)>,
                       std::underlying_type<typeof(decltype(global_comm_ranks)::value_type)>>);
    rcmpi = MPI_Allgatherv(local_comm_ranks.data(),
                           global_brick_count[get_local_comm_rank()],
                           type_to_mpi_type<typeof(decltype(local_comm_ranks)::value_type)>(),
                           global_comm_ranks.data(),
                           global_brick_count.data(),
                           scalar_displacements.data(),
                           type_to_mpi_type<typeof(decltype(global_comm_ranks)::value_type)>(),
                           mpi_comm);
    if(rcmpi != MPI_SUCCESS)
    {
        throw std::runtime_error("MPI_Allgatherv failed: " + std::to_string(rcmpi));
    }

    field.bricks.clear();
    field.bricks.reserve(num_global_bricks);
    std::vector<size_t> brick_lower(global_brick_length);
    std::vector<size_t> brick_upper(global_brick_length);
    std::vector<size_t> brick_strides(global_brick_length);
    for(std::remove_const_t<decltype(num_global_bricks)> ibrick = 0; ibrick < num_global_bricks;
        ++ibrick)
    {
        brick_lower.assign(global_lowers.data() + ibrick * global_brick_length,
                           global_lowers.data() + (ibrick + 1) * global_brick_length);
        brick_upper.assign(global_uppers.data() + ibrick * global_brick_length,
                           global_uppers.data() + (ibrick + 1) * global_brick_length);
        brick_strides.assign(global_strides.data() + ibrick * global_brick_length,
                             global_strides.data() + (ibrick + 1) * global_brick_length);
        // Add bricks one by one.
        rocfft_brick_t brick{brick_lower,
                             brick_upper,
                             brick_strides,
                             {global_comm_ranks[ibrick], global_devices[ibrick]}};
        rocfft_field_t::add_brick_internal(field, brick);
    }

    return rocfft_status_success;
}
#endif

#if defined ROCFFT_MPI_ENABLE
// Helper function to check that all of the values of a scalar are identical on all MPI ranks.
// Relies on MPI_MAX and MPI_MIN.
template <typename Tval>
bool all_mpi_ranks_same_scalar(const Tval val, MPI_Comm comm)
{
    // NB: these can be made async if we note that plan generation performance needs improvement.

    Tval valmax;
    auto rcmpi = MPI_Allreduce(&val, &valmax, 1, type_to_mpi_type<Tval>(), MPI_MAX, comm);
    if(rcmpi != MPI_SUCCESS)
        throw std::runtime_error("MPI_Allreduce failed in all_mpi_ranks_same_scalar");

    Tval valmin;
    rcmpi = MPI_Allreduce(&val, &valmin, 1, type_to_mpi_type<Tval>(), MPI_MIN, comm);
    if(rcmpi != MPI_SUCCESS)
        throw std::runtime_error("MPI_Allreduce failed in all_mpi_ranks_same_scalar");

    return valmax == valmin;
}
#endif

#ifdef ROCFFT_MPI_ENABLE
rocfft_status rocfft_plan_description_t::allgather_brick_params_mpi()
{
    if(comm_type == rocfft_comm_none)
        return rocfft_status_success;
    if(!mpi_comm)
    {
        // If the comm type is MPI, but the comm pointer is null, then return an error.
        return rocfft_status_failure;
    }
    auto rcmpi = MPI_SUCCESS;

    // Associate the bricks with the local communicator rank, and while we're at it, check that
    // all of the bricks have the same number of lengths.

    // TODO: add tests for various brick valid/invalid combinations.

    // Get the local brick array length.  If there are no bricks, this is zero.
    size_t local_bricklength = 0;
    for(auto& ifield : inFields)
    {
        for(auto& ibrick : ifield.bricks)
        {
            ibrick.location.comm_rank = get_local_comm_rank();
            if(local_bricklength == 0)
            {
                local_bricklength = ibrick.layout.get_full_rank();
            }
            else
            {
                if(local_bricklength != ibrick.layout.get_full_rank())
                {
                    return rocfft_status_failure;
                }
            }
        }
    }
    for(auto& ofield : outFields)
    {
        for(auto& obrick : ofield.bricks)
        {
            obrick.location.comm_rank = get_local_comm_rank();
            if(local_bricklength == 0)
            {
                local_bricklength = obrick.layout.get_full_rank();
            }
            else
            {
                if(local_bricklength != obrick.layout.get_full_rank())
                {
                    return rocfft_status_failure;
                }
            }
        }
    }
    // Communicate bricks between ranks.

    // Step 1: get the local brick dimension and then verify that this is the same on all ranks.
    // If a rank has a brick dimension of zero, that means that this rank didn't provide bricks,
    // which is ok.  However, it should not build its house out of straw.
    size_t global_brick_length = 0;
    {
        std::vector<decltype(local_bricklength)> all_brick_lengths(get_local_comm_size());
        rcmpi = MPI_Allgather(&local_bricklength,
                              1,
                              type_to_mpi_type<typeof(local_bricklength)>(),
                              all_brick_lengths.data(),
                              1,
                              type_to_mpi_type<typeof(decltype(all_brick_lengths)::value_type)>(),
                              mpi_comm);
        if(rcmpi != MPI_SUCCESS)
        {
            throw std::runtime_error("MPI_Allgather failed: " + std::to_string(rcmpi));
        }

        // Find first non-zero element:
        auto offset
            = distance(all_brick_lengths.begin(),
                       find_if(all_brick_lengths.begin(), all_brick_lengths.end(), [](auto x) {
                           return x != 0;
                       }));
        global_brick_length = all_brick_lengths[offset];
        if(!std::all_of(all_brick_lengths.begin() + offset,
                        all_brick_lengths.end(),
                        [global_brick_length](decltype(all_brick_lengths)::value_type i) {
                            return i == 0 || i == global_brick_length;
                        }))
        {
            // There are different non-zero brick lengths.
            return rocfft_status_failure;
        }
    }

    // Verify that all ranks have the same number of input and output fields.
    try
    {
        if(!all_mpi_ranks_same_scalar(inFields.size(), mpi_comm))
            return rocfft_status_failure;
        if(!all_mpi_ranks_same_scalar(outFields.size(), mpi_comm))
            return rocfft_status_failure;
    }
    catch(std::exception& e)
    {
        if(LOG_TRACE_ENABLED())
        {
            (*LogSingleton::GetInstance().GetTraceOS()) << e.what() << std::endl;
        }
        return rocfft_status_failure;
    }

    // Communicate the brick info so that all ranks know about all the bricks.
    for(auto& field : inFields)
    {
        const auto rcfft = allgather_brick_params_lus_mpi(field, global_brick_length);
        if(rcfft != rocfft_status_success)
        {
            return rcfft;
        }
    }
    for(auto& field : outFields)
    {
        const auto rcfft = allgather_brick_params_lus_mpi(field, global_brick_length);
        if(rcfft != rocfft_status_success)
        {
            return rcfft;
        }
    }

    // TODO: if some ranks do not have any input (or output), then we should make a
    // sub-communicator.  Need to figure out how to deal with completion though.

    return rocfft_status_success;
}
#endif

std::optional<rocfft_field_t> rocfft_field_t::get_other_embarrassingly_parallel_io_field(
    io_data_label           other_io,
    rocfft_transform_type   fft_type,
    rocfft_result_placement placement,
    bool                    other_innermost_length_is_odd) const
{
    if(bricks.empty())
    {
        throw std::logic_error(ROCFFT_CURRENT_FUNCTION + " cannot operate on empty fields");
    }

    if(!has_undistributed_length_axes())
    {
        throw std::logic_error(ROCFFT_CURRENT_FUNCTION
                               + " requires all bricks in the field to have undistributed lengths");
    }
    // copy bricks
    std::vector<rocfft_brick_t> ret_bricks = bricks;
    // modify/set brick layouts as needed
    for(size_t brick_idx = 0; brick_idx < bricks.size(); brick_idx++)
    {
        const auto& brick = bricks[brick_idx];
        if(placement == rocfft_placement_inplace)
        {
            const auto tmp = brick.layout.get_other_inplace_data_set_for(
                other_io, fft_type, other_innermost_length_is_odd);
            if(!tmp)
                return std::nullopt; // in-place cannot be done on that brick
            ret_bricks[brick_idx].layout = *tmp;
        }
        else
        {
            // use default, packed contiguous layout for the other I/O
            if(is_hermitian_domain(fft_type, other_io))
                ret_bricks[brick_idx].layout[0].upper = brick.layout[0].upper / 2 + 1;
            else if(is_real_domain(fft_type, other_io))
                ret_bricks[brick_idx].layout[0].upper
                    = 2 * (brick.layout[0].upper - 1) + (other_innermost_length_is_odd ? 1 : 0);
            ret_bricks[brick_idx].layout[0].inbuffer_stride = 1;
            for(size_t dim = 1; dim < brick.layout.get_full_rank(); dim++)
            {
                ret_bricks[brick_idx].layout[dim].inbuffer_stride
                    = ret_bricks[brick_idx].layout[dim - 1].inbuffer_stride
                      * ret_bricks[brick_idx].layout[dim - 1].logical_span();
            }
        }
    }
    return rocfft_field_t{std::move(ret_bricks)};
}

int rocfft_plan_description_t::get_local_comm_rank() const
{
#ifdef ROCFFT_MPI_ENABLE
    if(comm_type == rocfft_comm_none || !mpi_comm)
        return 0;

    int  mpi_rank = 0;
    auto rcmpi    = MPI_Comm_rank(mpi_comm, &mpi_rank);
    if(rcmpi != MPI_SUCCESS)
        throw std::runtime_error("MPI_Comm_rank failed: " + std::to_string(rcmpi));
    return mpi_rank;
#else
    return 0;
#endif
}

int rocfft_plan_description_t::get_local_comm_size() const
{
#ifdef ROCFFT_MPI_ENABLE
    if(comm_type == rocfft_comm_none || !mpi_comm)
        return 1;

    int  mpi_size = 0;
    auto rcmpi    = MPI_Comm_size(mpi_comm, &mpi_size);
    if(rcmpi != MPI_SUCCESS)
        throw std::runtime_error("MPI_Comm_rank failed: " + std::to_string(rcmpi));
    return mpi_size;
#else
    return 1;
#endif
}

// Give each of this rank's temp buffers an offset in its device's work buffer, letting
// buffers overlap only if their users never run at the same time, and store each
// device's resulting work buffer size in tempBufferUserAllocs:
// 1. find which items are guaranteed to complete before which, on this rank
// 2. collect this rank's temp buffers and the items using them
// 3. decide which pairs of buffers can share memory
// 4. place buffers largest first, each at the lowest offset clear of those it can't share with
void rocfft_plan_t::DetermineTempBufferUserAllocs()
{
    // ExecPlan::Wait() is a no-op unless mgpuPlan, so nothing can be ordered after such an item
    if(multiPlan.size() > 1
       && std::any_of(multiPlan.begin(), multiPlan.end(), [](const auto& item) {
              auto exec = dynamic_cast<const ExecPlan*>(item.get());
              return exec && !exec->mgpuPlan;
          }))
        throw std::logic_error("single-device ExecPlan mixed with other plan items");

    const auto local_comm_rank = desc.get_local_comm_rank();
    auto       item_is_local
        = [&](size_t i) { return multiPlan[i] && multiPlan[i]->ExecutesOnRank(local_comm_rank); };

    // number this rank's items; the steps below only look at those
    std::vector<size_t> local_items;
    for(size_t i = 0; i < multiPlan.size(); ++i)
    {
        if(item_is_local(i))
            local_items.push_back(i);
    }

    const auto num_local = local_items.size();

    // 1. which items complete before which, on this rank
    // has_ancestor[i][j] is true if local item j completes before local item i starts on
    // this rank, knowing that items only wait for their antecedents that run on this rank
    // NOTE: if found too slow for multi-device plans with O(10^3) bricks, consider 64-bit
    // words instead
    std::vector<std::vector<bool>> has_ancestor(num_local, std::vector<bool>(num_local));
    for(auto item : MultiPlanTopologicalSort())
    {
        const auto loc_item = std::lower_bound(local_items.begin(), local_items.end(), item);
        if(loc_item == local_items.end() || *loc_item != item)
            continue;
        const auto loc_i_idx = std::distance(local_items.begin(), loc_item);
        for(auto antecedent : multiPlanAntecedents[item])
        {
            const auto loc_antecedent
                = std::lower_bound(local_items.begin(), local_items.end(), antecedent);
            if(loc_antecedent == local_items.end() || *loc_antecedent != antecedent)
                continue;
            const auto loc_a_idx               = std::distance(local_items.begin(), loc_antecedent);
            has_ancestor[loc_i_idx][loc_a_idx] = true;
            for(size_t j = 0; j < num_local; ++j)
            {
                if(has_ancestor[loc_a_idx][j])
                    has_ancestor[loc_i_idx][j] = true;
            }
        }
    }

    // 2. this rank's temp buffers and the items using them
    struct BufferUse
    {
        InternalTempBuffer* buf;
        std::vector<size_t> users;
    };
    std::vector<BufferUse> uses;
    for(const auto& buf : tempBuffers)
    {
        if(buf->get_location().comm_rank != local_comm_rank)
            continue;
        auto&      use = uses.emplace_back(BufferUse{buf.get(), {}});
        const auto ptr = BufferPtr::temp(buf);
        for(size_t i = 0; i < num_local; ++i)
        {
            const auto& item = multiPlan[local_items[i]];
            if(item->ReadsFromBuffer(ptr) || item->WritesToBuffer(ptr))
                use.users.push_back(i);
        }
        // a buffer with no users can share memory with every other buffer
        assert(!use.users.empty());
    }

    // 3. buffers can share memory if one's users all complete before the other's start
    auto can_share = [&](const BufferUse& x, const BufferUse& y) {
        bool x_first = true;
        bool y_first = true;
        for(auto i : x.users)
        {
            for(auto j : y.users)
            {
                x_first = x_first && has_ancestor[j][i];
                y_first = y_first && has_ancestor[i][j];
            }
        }
        return x_first || y_first;
    };

    // 4. largest buffers first, each at the lowest offset clear of the placed buffers on
    // the same device that it can't share memory with (first fit)
    std::stable_sort(uses.begin(), uses.end(), [](const BufferUse& x, const BufferUse& y) {
        return x.buf->get_size_bytes() > y.buf->get_size_bytes();
    });
    tempBufferUserAllocs.assign(rocfft_scoped_device::device_count(), 0);
    for(auto x = uses.begin(); x != uses.end(); ++x)
    {
        std::vector<std::pair<size_t, size_t>> blocked_byte_ranges;
        for(auto y = uses.begin(); y != x; ++y)
        {
            if(y->buf->get_location() == x->buf->get_location() && !can_share(*x, *y))
                blocked_byte_ranges.emplace_back(y->buf->get_offset_bytes(),
                                                 y->buf->get_offset_bytes()
                                                     + y->buf->get_size_bytes());
        }
        std::sort(blocked_byte_ranges.begin(), blocked_byte_ranges.end());
        size_t offset = 0;
        for(const auto& [begin, end] : blocked_byte_ranges)
        {
            if(offset + x->buf->get_size_bytes() <= begin)
                break; // x fits in the gap before this range
            offset = std::max(offset, end);
        }
        x->buf->set_offset_bytes(offset);

        auto& alloc = tempBufferUserAllocs.at(x->buf->get_location().device);
        alloc       = std::max(alloc, offset + x->buf->get_size_bytes());
    }
}

static rocfft_status rocfft_plan_create_internal(rocfft_plan                   plan,
                                                 const rocfft_result_placement placement,
                                                 const rocfft_transform_type   transform_type,
                                                 const rocfft_precision        precision,
                                                 const size_t                  dimensions,
                                                 const size_t*                 lengths,
                                                 const size_t                  number_of_transforms,
                                                 const rocfft_plan_description description)
{
#ifdef ROCFFT_MPI_ENABLE
// TODO allgather for placement, transform_type, precision, dimensions, {lengths}, and
// number_of_transforms and validate that all ranks' args are identical, before proceeding
#endif
    if(dimensions == 0 || dimensions > 3)
    {
        return rocfft_status_invalid_dimensions;
    }

    if(std::any_of(lengths, lengths + dimensions, [](size_t length) { return length == 0; })
       || number_of_transforms == 0)
    {
        return rocfft_status_invalid_arg_value;
    }

    try
    {
        plan->placement     = placement;
        plan->precision     = precision;
        plan->transformType = transform_type;

        if(description)
        {
            plan->desc = *description;
        }
        const auto rcfft = plan->desc.finalize_and_validate_for(
            transform_type, placement, precision, lengths, dimensions, number_of_transforms);
        if(rcfft != rocfft_status_success)
            return rcfft;

        log_bench(rocfft_bench_command(plan));

        if(!plan->BuildEmbarrassinglyParallelPlan())
        {
#ifdef ROCFFT_RCCL_ENABLE
            // communications may be required: init rccl before any plan-building
            // path is chosen. On failure it leaves rccl empty and we fall back to
            // the P2P / A2A paths
            plan->InitRCCLCommunicator();
#endif
            // Construct the plan
            // Note: both BuildOptMultiDevicePlan and BuildMultiDevicePlan
            // reject single-device configurations
            if(!plan->BuildOptMultiDevicePlan() && !plan->BuildMultiDevicePlan())
            {
                // Plan is configured for single-device operations or the multi-device plan
                // creation failed. Either way, a single-device execution is used, possibly
                // with gather/scatter steps.
                plan->MakeSingleDevPlanWithGatherScatterIfNeeded();
            }
        }

        // Roll up all of the information on individual temp buffers
        // that the plan will require into a single number per device
        // that we will request users to allocate.
        plan->DetermineTempBufferUserAllocs();

        return rocfft_status_success;
    }
    catch(std::exception& e)
    {
        if(LOG_TRACE_ENABLED())
        {
            (*LogSingleton::GetInstance().GetTraceOS()) << e.what() << std::endl;
        }
        return rocfft_status_failure;
    }
}

rocfft_status rocfft_plan_create(rocfft_plan*                  plan,
                                 const rocfft_result_placement placement,
                                 const rocfft_transform_type   transform_type,
                                 const rocfft_precision        precision,
                                 const size_t                  dimensions,
                                 const size_t*                 lengths,
                                 const size_t                  number_of_transforms,
                                 const rocfft_plan_description description)
try
{
    if(!plan)
        return rocfft_status_invalid_arg_value;

    // Alloc plan internally, don't assign it to the user's pointer
    // until we're sure we've succeeded
    auto plan_temp = std::make_unique<rocfft_plan_t>();

    size_t log_len[3] = {1, 1, 1};
    if(dimensions > 0)
        log_len[0] = lengths[0];
    if(dimensions > 1)
        log_len[1] = lengths[1];
    if(dimensions > 2)
        log_len[2] = lengths[2];

    log_trace(__func__,
              "plan",
              plan_temp.get(),
              "placement",
              placement,
              "transform_type",
              transform_type,
              "precision",
              precision,
              "dimensions",
              dimensions,
              "lengths",
              std::make_pair(lengths, dimensions),
              "number_of_transforms",
              number_of_transforms,
              "description",
              description);

    auto ret = rocfft_plan_create_internal(plan_temp.get(),
                                           placement,
                                           transform_type,
                                           precision,
                                           dimensions,
                                           lengths,
                                           number_of_transforms,
                                           description);
    if(ret == rocfft_status_success)
        *plan = plan_temp.release();
    return ret;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_destroy(rocfft_plan plan)
try
{
    log_trace(__func__, "plan", plan);
    delete plan;
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_get_work_buffer_size(const rocfft_plan plan, size_t* size_in_bytes)
try
{
    if(!plan)
        return rocfft_status_failure;

    if(!size_in_bytes)
        return rocfft_status_invalid_arg_value;

    auto sizes_per_device = plan->WorkBufBytesPerDevice();
    int  currentDevice    = hipInvalidDeviceId;
    if(hipGetDevice(&currentDevice) != hipSuccess)
        return rocfft_status_failure;
    *size_in_bytes = sizes_per_device[currentDevice];
    log_trace(__func__, "plan", plan, "size_in_bytes ptr", size_in_bytes, "val", *size_in_bytes);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

rocfft_status rocfft_plan_get_print(const rocfft_plan plan)
try
{
    log_trace(__func__, "plan", plan);
    rocfft_cout << std::endl;
    rocfft_cout << "precision: " << precision_name(plan->precision) << std::endl;

    rocfft_cout << "transform type: ";
    switch(plan->transformType)
    {
    case rocfft_transform_type_complex_forward:
        rocfft_cout << "complex forward";
        break;
    case rocfft_transform_type_complex_inverse:
        rocfft_cout << "complex inverse";
        break;
    case rocfft_transform_type_real_forward:
        rocfft_cout << "real forward";
        break;
    case rocfft_transform_type_real_inverse:
        rocfft_cout << "real inverse";
        break;
    }
    rocfft_cout << std::endl;

    rocfft_cout << "result placement: ";
    switch(plan->placement)
    {
    case rocfft_placement_inplace:
        rocfft_cout << "in-place";
        break;
    case rocfft_placement_notinplace:
        rocfft_cout << "not in-place";
        break;
    default:
        rocfft_cout << "unset";
        break;
    }
    rocfft_cout << std::endl;
    rocfft_cout << std::endl;

    rocfft_cout << "input array type: ";
    switch(plan->desc.input_layout.get_array_type())
    {
    case rocfft_array_type_complex_interleaved:
        rocfft_cout << "complex interleaved";
        break;
    case rocfft_array_type_complex_planar:
        rocfft_cout << "complex planar";
        break;
    case rocfft_array_type_real:
        rocfft_cout << "real";
        break;
    case rocfft_array_type_hermitian_interleaved:
        rocfft_cout << "hermitian interleaved";
        break;
    case rocfft_array_type_hermitian_planar:
        rocfft_cout << "hermitian planar";
        break;
    default:
        rocfft_cout << "unset";
        break;
    }
    rocfft_cout << std::endl;

    rocfft_cout << "output array type: ";
    switch(plan->desc.output_layout.get_array_type())
    {
    case rocfft_array_type_complex_interleaved:
        rocfft_cout << "complex interleaved";
        break;
    case rocfft_array_type_complex_planar:
        rocfft_cout << "comple planar";
        break;
    case rocfft_array_type_real:
        rocfft_cout << "real";
        break;
    case rocfft_array_type_hermitian_interleaved:
        rocfft_cout << "hermitian interleaved";
        break;
    case rocfft_array_type_hermitian_planar:
        rocfft_cout << "hermitian planar";
        break;
    default:
        rocfft_cout << "unset";
        break;
    }
    rocfft_cout << std::endl;
    rocfft_cout << std::endl;

    rocfft_cout << "dimensions: " << plan->desc.rank() << std::endl;

    const auto lengths = plan->get_user_facing_lengths();
    rocfft_cout << "lengths: " << lengths[0];
    for(size_t i = 1; i < plan->desc.rank(); i++)
        rocfft_cout << ", " << lengths[i];
    rocfft_cout << std::endl;
    rocfft_cout << "batch size: " << plan->desc.batch() << std::endl;
    rocfft_cout << std::endl;

    rocfft_cout << "input offset: " << plan->desc.inOffset[0];
    if((plan->desc.input_layout.get_array_type() == rocfft_array_type_complex_planar)
       || (plan->desc.input_layout.get_array_type() == rocfft_array_type_hermitian_planar))
        rocfft_cout << ", " << plan->desc.inOffset[1];
    rocfft_cout << std::endl;

    rocfft_cout << "output offset: " << plan->desc.outOffset[0];
    if((plan->desc.output_layout.get_array_type() == rocfft_array_type_complex_planar)
       || (plan->desc.output_layout.get_array_type() == rocfft_array_type_hermitian_planar))
        rocfft_cout << ", " << plan->desc.outOffset[1];
    rocfft_cout << std::endl;
    rocfft_cout << std::endl;

    const auto input_strides = plan->desc.input_layout.strides();
    if(!input_strides.empty())
        rocfft_cout << "input strides: " << input_strides[0];
    for(size_t i = 1; i < input_strides.size(); i++)
        rocfft_cout << ", " << input_strides[i];
    rocfft_cout << std::endl;

    const auto output_strides = plan->desc.output_layout.strides();
    if(!output_strides.empty())
        rocfft_cout << "output strides: " << output_strides[0];
    for(size_t i = 1; i < output_strides.size(); i++)
        rocfft_cout << ", " << output_strides[i];
    rocfft_cout << std::endl;

    rocfft_cout << "input distance: " << plan->desc.input_layout.distance() << std::endl;
    rocfft_cout << "output distance: " << plan->desc.output_layout.distance() << std::endl;
    rocfft_cout << std::endl;

    plan->desc.loadOps.print(rocfft_cout, {});
    plan->desc.storeOps.print(rocfft_cout, {});
    rocfft_cout << std::endl;

    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

ROCFFT_EXPORT rocfft_status rocfft_get_version_string(char* buf, const size_t len)
try
{
    log_trace(__func__, "buf", static_cast<void*>(buf), "len", len);
    // include nul terminator
    const auto version_len = std::strlen(ROCFFT_VERSION_STRING) + 1;
    if(!buf)
        return rocfft_status_failure;
    if(len < version_len)
        return rocfft_status_invalid_arg_value;
    std::memcpy(buf, ROCFFT_VERSION_STRING, version_len);
    return rocfft_status_success;
}
catch(...)
{
    return rocfft_handle_exception();
}

// Compute the large twd decomposition base
// 2-Steps:
//  e.g., ( CeilPo2(10000)+ 1 ) / 2 , returns 7 : (2^7)*(2^7) = 16384 >= 10000
// 3-Steps:
//  e.g., ( CeilPo2(10000)+ 2 ) / 3 , returns 5 : (2^5)*(2^5)*(2^5) = 32768 >= 10000
void get_large_twd_base_steps(size_t large1DLen, bool use3steps, size_t& base, size_t& steps)
{
    // use3steps, then 16^3 ~ 64^3, basically enough for 262144
    // else, base is 8 (2^8 = 256), could be 2-steps 256^2 = 65536, if exceed, then is 256^3, and so on..
    base = use3steps ? std::min((size_t)6, std::max((size_t)4, (CeilPo2(large1DLen) + 2) / 3)) : 8;

    // but we still want to know the exact steps we will loop
    steps                  = 0;
    size_t lenLargeTwdBase = pow(2, base);
    while(pow(lenLargeTwdBase, steps) < large1DLen)
        steps++;

    if(base == 8 && steps > 3)
        throw std::runtime_error(
            "large-twd-base 8 could be 2,3 steps, but not supported for 4-steps yet");
    if(base < 8 && steps != 3)
        throw std::runtime_error("large-twd-base for 4,5,6 must be 3-steps");
}

bool BufferIsUnitStride(ExecPlan& execPlan, OperatingBuffer buf)
{
    // temp buffers are unit stride
    if(buf != OB_USER_IN && buf != OB_USER_OUT)
        return true;

    if(execPlan.isUnitStride.find(buf) != execPlan.isUnitStride.end())
        return execPlan.isUnitStride.at(buf);

    auto stride = (buf == OB_USER_IN) ? execPlan.rootPlan->inStride : execPlan.rootPlan->outStride;
    auto length = (buf == OB_USER_IN) ? execPlan.iLength : execPlan.oLength;
    auto dist   = (buf == OB_USER_IN) ? execPlan.rootPlan->iDist : execPlan.rootPlan->oDist;
    size_t curStride = 1;
    do
    {
        if(stride.front() != curStride)
            return false;
        curStride *= length.front();
        stride.erase(stride.begin());
        length.erase(length.begin());
    } while(!stride.empty());

    // NB: users may input incorrect i/o-dist value for inplace transform
    //     however, when the batch-size is 1, we can simply make it permissive
    //     since the dist is not used in single batch. But note that we still need
    //     to pass the above do-while to ensure all the previous strides are valid.
    bool result = (execPlan.rootPlan->batch == 1) || (curStride == dist);

    execPlan.isUnitStride[buf] = result;
    return result;
}

void TreeNode::CopyNodeData(const TreeNode& srcNode)
{
    dimension = srcNode.dimension;
    batch     = srcNode.batch;
    length    = srcNode.length;
    if(!srcNode.outputLength.empty())
        outputLength = srcNode.outputLength;
    inStride        = srcNode.inStride;
    outStride       = srcNode.outStride;
    iDist           = srcNode.iDist;
    oDist           = srcNode.oDist;
    iOffset         = srcNode.iOffset;
    oOffset         = srcNode.oOffset;
    placement       = srcNode.placement;
    precision       = srcNode.precision;
    direction       = srcNode.direction;
    inArrayType     = srcNode.inArrayType;
    outArrayType    = srcNode.outArrayType;
    allowInplace    = srcNode.allowInplace;
    allowOutofplace = srcNode.allowOutofplace;

    // conditional/optional
    large1D        = srcNode.large1D;
    largeTwd3Steps = srcNode.largeTwd3Steps;
    largeTwdBase   = srcNode.largeTwdBase;
    blue           = srcNode.blue;

    //
    obIn  = srcNode.obIn;
    obOut = srcNode.obOut;

    // NB:
    //   we don't copy this since it's possible we're copying
    //   a node to another one that is different scheme/derived class
    //   (for example, when doing fusion).
    //   The src ebtype could be incorrect in the new node
    //   so we don't copy this value, the target node already sets its value
    // ebtype      = srcNode.ebtype;
}

void TreeNode::CopyNodeData(const NodeMetaData& data)
{
    dimension = data.dimension;
    batch     = data.batch;
    length    = data.length;
    if(!data.outputLength.empty())
        outputLength = data.outputLength;
    inStride     = data.inStride;
    outStride    = data.outStride;
    iDist        = data.iDist;
    oDist        = data.oDist;
    iOffset      = data.iOffset;
    oOffset      = data.oOffset;
    placement    = data.placement;
    precision    = data.precision;
    direction    = data.direction;
    inArrayType  = data.inArrayType;
    outArrayType = data.outArrayType;
}

bool TreeNode::isPlacementAllowed(rocfft_result_placement test_placement) const
{
    return (test_placement == rocfft_placement_inplace) ? allowInplace : allowOutofplace;
}

bool TreeNode::isOutBufAllowed(OperatingBuffer oB) const
{
    return (oB & allowedOutBuf) != 0;
}

bool TreeNode::isOutArrayTypeAllowed(rocfft_array_type oArrayType) const
{
    return allowedOutArrayTypes.count(oArrayType) > 0;
}

bool TreeNode::isLeafNode() const
{
    return nodeType == NT_LEAF;
}

LeafNode& TreeNode::getLeafNode()
{
    return dynamic_cast<LeafNode&>(*this);
}

const LeafNode& TreeNode::getLeafNode() const
{
    return dynamic_cast<const LeafNode&>(*this);
}

// Tree node builders

// NB:
// Don't assign inArrayType and outArrayType when building any tree node.
// That should be done in buffer assignment stage or
// TraverseTreeAssignPlacementsLogicA().

void TreeNode::RecursiveBuildTree(SchemeTree* solution_scheme)
{
    // Some-Common-Work...
    // We must follow the placement of RootPlan, so needs to make it explicit
    if(isRootNode())
    {
        allowInplace    = (placement == rocfft_placement_inplace);
        allowOutofplace = !allowInplace;
    }

    SchemeTreeVec& child_scheme
        = (solution_scheme) ? solution_scheme->children : EmptySchemeTreeVec;

    // overridden by each derived class
    BuildTree_internal(child_scheme);
}

void TreeNode::SanityCheck(SchemeTree* solution_scheme, std::vector<FMKey>& kernel_keys)
{
    // no un-defined node is allowed in the tree
    if(nodeType == NT_UNDEFINED)
        throw std::runtime_error("NT_UNDEFINED node");

    // Check buffer: all operating buffers have been assigned
    if(obIn == OB_UNINIT)
        throw std::runtime_error("obIn un-init");
    if(obOut == OB_UNINIT)
        throw std::runtime_error("obOut un-init");
    if((obIn == obOut) && (placement != rocfft_placement_inplace))
        throw std::runtime_error("[obIn,obOut] mismatch placement inplace");
    if((obIn != obOut) && (placement != rocfft_placement_notinplace))
        throw std::runtime_error("[obIn,obOut] mismatch placement out-of-place");

    // Check length and stride and dimension:
    if(length.size() != inStride.size())
        throw std::runtime_error("length.size() mismatch inStride.size()");
    if(length.size() != outStride.size())
        throw std::runtime_error("length.size() mismatch outStride.size()");
    if(length.size() < dimension)
        throw std::runtime_error("not enough length[] for dimension");

    // make sure the tree has the same decomposition way as in solution map
    if(solution_scheme)
    {
        if(childNodes.size() != solution_scheme->children.size())
            throw std::runtime_error("scheme-decomposition error: plan-tree != scheme-tree");
        if(scheme != solution_scheme->curScheme)
            throw std::runtime_error("scheme-decomposition error: node-scheme != solution-scheme");
        // Add any other scheme-specific assumptions omitted in the map's keys below
        switch(solution_scheme->curScheme)
        {
        case CS_REAL_TRANSFORM_EVEN:
            if(inStride.front() != 1 || outStride.front() != 1)
                throw std::runtime_error("scheme-decomposition error: CS_REAL_TRANSFORM_EVEN "
                                         "schemes cannot be used with non-unit strides");
            break;
        default:
            break;
        }
    }

    OperatingBuffer previousOut = obIn;
    for(size_t id = 0; id < childNodes.size(); ++id)
    {
        auto&       child = childNodes[id];
        SchemeTree* child_scheme
            = (solution_scheme) ? solution_scheme->children[id].get() : nullptr;

        // 1. Recursively check child
        child->SanityCheck(child_scheme, kernel_keys);

        // 2. Assert that the kernel chain is connected
        // Note: The Bluestein algorithm uses setup nodes that aren't
        // connected in the chain.

        if(child->IsBluesteinChirpSetup())
            continue;
        if(child->obIn != previousOut)
            throw std::runtime_error("Sanity Check failed: " + PrintScheme(child->scheme)
                                     + " input " + PrintOperatingBuffer(child->obIn)
                                     + " does not match previous output "
                                     + PrintOperatingBuffer(previousOut));
        previousOut = child->obOut;
    }
}

bool TreeNode::fuse_CS_KERNEL_TRANSPOSE_Z_XY()
{
    if(pool.has_SBRC_kernel(length[0], precision))
    {
        auto kernel = pool.get_kernel(
            FMKey(length[0], precision, CS_KERNEL_STOCKHAM_BLOCK_RC, TILE_ALIGNED));
        size_t bwd = kernel.transforms_per_block;
        if((length[1] >= bwd) && (length[2] >= bwd) && (length[1] * length[2] % bwd == 0))
            return true;
    }

    return false;
}

bool TreeNode::fuse_CS_KERNEL_TRANSPOSE_XY_Z()
{
    if(pool.has_SBRC_kernel(length[0], precision))
    {
        if((length[0] == length[2]) // limit to original "cubic" case
           && (length[0] / 2 + 1 == length[1])
           && !IsPo2(length[0]) // Need more investigation for diagonal transpose
        )
            return true;
    }
    return false;
}

bool TreeNode::fuse_CS_KERNEL_STK_R2C_TRANSPOSE()
{
    if(pool.has_SBRC_kernel(length[0], precision)) // kernel available
    {
        if((length[0] * 2 == length[1]) // limit to original "cubic" case
           && (length.size() == 2 || length[1] == length[2]) // 2D or 3D
        )
            return true;
    }
    return false;
}

void TreeNode::ApplyFusion()
{
    // Do the final fusion after the buffer assign is completed
    for(auto& fuse : fuseShims)
    {
        // the flag was overwritten by execPlan (according to the arch for some specical cases)
        if(!fuse->IsSchemeFusable())
            continue;

        auto fused = fuse->FuseKernels();
        if(fused)
        {
            auto firstFusedNode = fuse->FirstFuseNode();
            this->RecursiveInsertNode(firstFusedNode, fused);

            // iterate from first to last to remove old nodes
            fuse->ForEachNode([=, this](TreeNode* node) { this->RecursiveRemoveNode(node); });
        }
    }

    for(auto& child : childNodes)
        child->ApplyFusion();
}

void TreeNode::RefreshTree()
{
    if(childNodes.empty())
        return;

    for(auto& child : childNodes)
        child->RefreshTree();

    // only modify nodes that work with user data, and skip Bluestein
    // nodes that only set up the chirp buffer
    auto firstIt = std::find_if_not(
        childNodes.begin(), childNodes.end(), [](const std::unique_ptr<TreeNode>& n) {
            return n->IsBluesteinChirpSetup();
        });
    // if these children are all setup nodes, there's nothing further to refresh
    if(firstIt == childNodes.end())
        return;
    // The fused Bluestein chirp-setup stage never reaches here: its children
    // inherit blue members effectively identifying them as chirp-setup nodes,
    // so the "firstIt == childNodes.end()" above already returned.
    assert(GetBluesteinFuseType() != BFT_FWD_CHIRP
           && "Fused Bluestein chirp-setup nodes must not refresh");

    auto first = firstIt->get();
    auto last  = childNodes.back().get();

    this->obIn      = first->obIn;
    this->obOut     = last->obOut;
    this->placement = (obIn == obOut) ? rocfft_placement_inplace : rocfft_placement_notinplace;

    // even-length real transform nodes need to have real
    // input/output even if their first/last child treats the
    // real data as complex
    const bool isRealEvenNode = scheme == CS_REAL_TRANSFORM_EVEN || scheme == CS_REAL_2D_EVEN
                                || scheme == CS_REAL_3D_EVEN || scheme == CS_REAL_3D_PP;
    if(isRealEvenNode && direction == -1)
        this->inArrayType = rocfft_array_type_real;
    else
        this->inArrayType = first->inArrayType;

    if(isRealEvenNode && direction == 1)
        this->outArrayType = rocfft_array_type_real;
    else
        this->outArrayType = last->outArrayType;
}

void TreeNode::AssignParams()
{
    if((length.size() != inStride.size()) || (length.size() != outStride.size()))
        throw std::runtime_error("length size mismatches stride size");

    for(auto& child : childNodes)
    {
        child->inStride.clear();
        child->outStride.clear();
    }

    AssignParams_internal();
}

///////////////////////////////////////////////////////////////////////////////
/// Collect leaf node
void TreeNode::CollectLeaves(std::vector<TreeNode*>& seq, std::vector<FuseShim*>& fuseSeq)
{
    // re-collect after kernel fusion, so clear the previous collected elements
    if(isRootNode())
    {
        seq.clear();
        fuseSeq.clear();
    }

    if(nodeType == NT_LEAF)
    {
        seq.push_back(this);
    }
    else
    {
        for(auto& child : childNodes)
            child->CollectLeaves(seq, fuseSeq);

        for(auto& fuse : fuseShims)
            fuseSeq.push_back(fuse.get());
    }
}

// Important: Make sure the order of the fuse-shim is consistent with the execSeq
// This is essential for BackTracking in BufferAssignment
void OrderFuseShims(std::vector<TreeNode*>& seq, std::vector<FuseShim*>& fuseSeq)
{
    std::vector<FuseShim*> reordered;
    for(auto node : seq)
    {
        for(size_t fuseID = 0; fuseID < fuseSeq.size(); ++fuseID)
        {
            if(node == fuseSeq[fuseID]->FirstFuseNode())
            {
                reordered.emplace_back(fuseSeq[fuseID]);
                break;
            }
        }
    }

    if(reordered.size() != fuseSeq.size())
        throw std::runtime_error("reorder fuse shim list error");

    fuseSeq.swap(reordered);
}

void CheckFuseShimForArch(ExecPlan& execPlan)
{
    // for gfx906...
    if(is_device_gcn_arch(execPlan.deviceProp, "gfx906"))
    {
        auto& fusions = execPlan.fuseShims;
        for(auto& fusion : fusions)
        {
            if(fusion->fuseType == FT_STOCKHAM_WITH_TRANS
               && fusion->FirstFuseNode()->length[0] == 168)
            {
                fusion->OverwriteFusableFlag(false);

                // remove it from the execPlan list
                fusions.erase(std::remove(fusions.begin(), fusions.end(), fusion), fusions.end());
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
/// Calculate work memory requirements,
/// note this should be done after buffer assignment and deciding oDist
void TreeNode::DetermineBufferMemory(size_t& tmpBufSize,
                                     size_t& cmplxForRealSize,
                                     size_t& blueSize,
                                     size_t& chirpSize)
{
    if(nodeType == NT_LEAF)
    {
        // fused Bluestein stages writing to OB_TEMP_BLUESTEIN write at an offset
        // reserved for the transform of the chirp signal (padded_length elements)
        // TODO: revise this once offsets are handled natively in data_set_t struct
        auto obOut_elem_count
            = blue && blue->get_conv_buf_layout(io_data_label::OUTPUT)
                  ? blue->get_conv_buf_layout(io_data_label::OUTPUT)->buffer_element_count()
                        + (obOut == OB_TEMP_BLUESTEIN ? blue->get_padded_length() : 0)
                  : compute_ptrdiff(LengthForOutStride(), outStride, batch, oDist);

        if(scheme == CS_KERNEL_CHIRP && blue)
            chirpSize = std::max(blue->get_padded_length(), chirpSize);

        if(obOut == OB_TEMP_BLUESTEIN)
            blueSize = std::max(obOut_elem_count, blueSize);

        if(obOut == OB_TEMP_CMPLX_FOR_REAL)
            cmplxForRealSize = std::max(obOut_elem_count, cmplxForRealSize);

        if(obOut == OB_TEMP)
            tmpBufSize = std::max(obOut_elem_count, tmpBufSize);
    }

    for(auto& child : childNodes)
        child->DetermineBufferMemory(tmpBufSize, cmplxForRealSize, blueSize, chirpSize);
}

void TreeNode::Print(rocfft_ostream& os, const int indent) const
{

    std::string indentStr;
    int         i = indent;
    while(i--)
        indentStr += "    ";

    os << "\n" << indentStr << "scheme: " << PrintScheme(scheme);
    os << "\n" << indentStr << "dimension: " << dimension;
    os << "\n" << indentStr << "batch: " << batch;
    os << "\n" << indentStr << "length: ";
    for(const auto val : length)
    {
        os << " " << val;
    }
    if(!outputLength.empty() && outputLength != length)
    {
        os << "\n" << indentStr << "outputLength:";
        for(const auto val : outputLength)
        {
            os << " " << val;
        }
    }

    os << "\n" << indentStr << "iStrides: ";
    for(size_t i = 0; i < inStride.size(); i++)
        os << inStride[i] << " ";

    if(blue && blue->get_conv_buf_layout(io_data_label::INPUT).has_value())
    {
        os << "\n" << indentStr << "iStridesBlue: ";
        const auto isb = blue->get_conv_buf_layout(io_data_label::INPUT)->strides();
        for(size_t i = 0; i < isb.size(); i++)
            os << isb[i] << " ";
    }

    os << "\n" << indentStr << "oStrides: ";
    for(size_t i = 0; i < outStride.size(); i++)
        os << outStride[i] << " ";

    if(blue && blue->get_conv_buf_layout(io_data_label::OUTPUT).has_value())
    {
        os << "\n" << indentStr << "oStridesBlue: ";
        const auto osb = blue->get_conv_buf_layout(io_data_label::OUTPUT)->strides();
        for(size_t i = 0; i < osb.size(); i++)
            os << osb[i] << " ";
    }

    if(iOffset)
    {
        os << "\n" << indentStr;
        os << "iOffset: " << iOffset;
    }
    if(oOffset)
    {
        os << "\n" << indentStr;
        os << "oOffset: " << oOffset;
    }

    os << "\n" << indentStr;
    os << "iDist: " << iDist;
    if(blue && blue->get_conv_buf_layout(io_data_label::INPUT).has_value())
    {
        os << "\n" << indentStr;
        os << "iDistBlue: " << blue->get_conv_buf_layout(io_data_label::INPUT)->distance();
    }
    os << "\n" << indentStr;
    os << "oDist: " << oDist;
    if(blue && blue->get_conv_buf_layout(io_data_label::OUTPUT).has_value())
    {
        os << "\n" << indentStr;
        os << "oDistBlue: " << blue->get_conv_buf_layout(io_data_label::OUTPUT)->distance();
    }

    os << "\n" << indentStr;
    os << "direction: " << direction;

    os << "\n" << indentStr;
    os << "placement: " << PrintPlacement(placement);

    os << "\n" << indentStr;
    os << precision_name(precision) << "-precision";

    os << std::endl << indentStr;
    os << "array type: ";
    os << PrintArrayType(inArrayType);
    os << " -> ";
    os << PrintArrayType(outArrayType);

    if(large1D)
    {
        os << "\n" << indentStr << "large1D: " << large1D;
        os << "\n" << indentStr << "largeTwdBase: " << largeTwdBase;
        os << "\n" << indentStr << "largeTwdSteps: " << ltwdSteps;
    }
    if(twiddles)
    {
        os << "\n"
           << indentStr << "twiddle table length: " << twiddles_size / complex_type_size(precision);
    }
    if(twiddles_large)
    {
        os << "\n"
           << indentStr
           << "large twiddle table length: " << twiddles_large_size / complex_type_size(precision);
    }
    if(blue)
        os << "\n" << indentStr << "lengthBlue: " << blue->get_padded_length();
    os << "\n";
    switch(ebtype)
    {
    case EmbeddedType::NONE:
        break;
    case EmbeddedType::C2Real_PRE:
        os << indentStr << "EmbeddedType: C2Real_PRE\n";
        break;
    case EmbeddedType::Real2C_POST:
        os << indentStr << "EmbeddedType: Real2C_POST\n";
        break;
    }

    os << indentStr << "SBRC_Trans_Type: " << PrintSBRCTransposeType(sbrcTranstype);
    os << "\n";

    switch(intrinsicMode)
    {
    case IntrinsicAccessType::DISABLE_BOTH:
        break;
    case IntrinsicAccessType::ENABLE_LOAD_ONLY:
        os << indentStr << "Intrinsic Mode: LOAD_ONLY\n";
        break;
    case IntrinsicAccessType::ENABLE_BOTH:
        os << indentStr << "Intrinsic Mode: LOAD_AND_STORE\n";
        break;
    }

    os << indentStr << "Direct_to_from_Reg: " << PrintDirectToFromRegMode(dir2regMode);
    os << "\n";
    if(loadOps)
        loadOps->print(os, indentStr);
    if(storeOps)
        storeOps->print(os, indentStr);

    os << indentStr << PrintOperatingBuffer(obIn) << " -> " << PrintOperatingBuffer(obOut) << "\n";
    os << indentStr << PrintOperatingBufferCode(obIn) << " -> " << PrintOperatingBufferCode(obOut)
       << "\n";

    for(auto c = comments.begin(); c != comments.end(); c++)
    {
        if(c == comments.begin())
            os << "\n";
        os << indentStr << "comment: " << *c << "\n";
    }

    if(childNodes.size())
    {
        for(auto& children_p : childNodes)
        {
            children_p->Print(os, indent + 1);
        }
    }

    os << std::flush;
}

void TreeNode::RecursiveFindChildNodes(const ComputeScheme&    findScheme,
                                       std::vector<TreeNode*>& nodes)
{
    if(scheme == findScheme)
        nodes.emplace_back(this);

    for(auto& child : childNodes)
        child->RecursiveFindChildNodes(findScheme, nodes);
}

void TreeNode::RecursiveCopyNodeData(const TreeNode& srcNode)
{
    CopyNodeData(srcNode);

    if(childNodes.size() != srcNode.childNodes.size())
        throw std::runtime_error("Invalid copy of source tree data");

    std::size_t i = 0;
    for(auto& child : childNodes)
    {
        child->CopyNodeData(*srcNode.childNodes[i]);
        ++i;
    }
}

void TreeNode::RecursiveRemoveNode(TreeNode* node)
{
    for(auto& child : childNodes)
        child->RecursiveRemoveNode(node);
    childNodes.erase(std::remove_if(childNodes.begin(),
                                    childNodes.end(),
                                    [node](const std::unique_ptr<TreeNode>& child) {
                                        return child.get() == node;
                                    }),
                     childNodes.end());
}

void TreeNode::RecursiveInsertNode(TreeNode* pos, std::unique_ptr<TreeNode>& newNode)
{
    auto found = std::find_if(
        childNodes.begin(), childNodes.end(), [pos](const std::unique_ptr<TreeNode>& child) {
            return child.get() == pos;
        });
    if(found != childNodes.end())
    {
        childNodes.insert(found, std::move(newNode));
    }
    else
    {
        for(auto& child : childNodes)
            child->RecursiveInsertNode(pos, newNode);
    }
}

TreeNode* TreeNode::GetFirstLeaf()
{
    return (nodeType == NT_LEAF) ? this : childNodes.front()->GetFirstLeaf();
}

TreeNode* TreeNode::GetLastLeaf()
{
    return (nodeType == NT_LEAF) ? this : childNodes.back()->GetLastLeaf();
}

TreeNode* TreeNode::GetRealEvenAncestor()
{
    // If no ancestor, stop
    if(!parent)
        return nullptr;

    // If parent is directly an even-length plan, then that's what
    // we're looking for
    if(parent->scheme == CS_REAL_TRANSFORM_EVEN || parent->scheme == CS_REAL_2D_EVEN
       || parent->scheme == CS_REAL_3D_EVEN || parent->scheme == CS_REAL_3D_PP)
        return parent;

    // Otherwise keep looking up the tree
    return parent->GetRealEvenAncestor();
}

TreeNode* TreeNode::GetPartialPassAncestor() const
{
    if(!parent)
        return nullptr;

    if(parent->scheme == CS_3D_PP || parent->scheme == CS_REAL_3D_PP)
        return parent;

    return parent->GetPartialPassAncestor();
}

// remove a leaf node from the plan completely - plan optimization
// can remove unnecessary nodes to skip unnecessary work.
void RemoveNode(ExecPlan& execPlan, TreeNode* node)
{
    auto& execSeq = execPlan.execSeq;
    // remove it from the non-owning leaf nodes
    execSeq.erase(std::remove(execSeq.begin(), execSeq.end(), node), execSeq.end());

    // remove it from the tree structure
    execPlan.rootPlan->RecursiveRemoveNode(node);
}

// insert a leaf node to the plan, bot execSeq and tree - plan optimization
void InsertNode(ExecPlan& execPlan, TreeNode* pos, std::unique_ptr<TreeNode>& newNode)
{
    auto& execSeq = execPlan.execSeq;
    // insert it to execSeq, before pos
    execSeq.insert(std::find(execSeq.begin(), execSeq.end(), pos), newNode.get());

    // insert it before pos in the tree structure
    execPlan.rootPlan->RecursiveInsertNode(pos, newNode);
}

std::pair<TreeNode*, TreeNode*> ExecPlan::get_load_store_nodes() const
{
    const auto& seq = execSeq;

    // look forward for the first node that reads from input
    auto load_it = std::find_if(
        seq.begin(), seq.end(), [&](const TreeNode* n) { return n->obIn == rootPlan->obIn; });
    TreeNode* load = load_it == seq.end() ? nullptr : *load_it;

    // look backward for the last node that writes to output
    auto store_it = std::find_if(
        seq.rbegin(), seq.rend(), [&](const TreeNode* n) { return n->obOut == rootPlan->obOut; });
    TreeNode* store = store_it == seq.rend() ? nullptr : *store_it;

    assert(load && store);
    return std::make_pair(load, store);
}

void RuntimeCompilePlan(ExecPlan& execPlan)
{
    std::string kernel_name;
    bool        is_tuning = TuningBenchmarker::GetSingleton().IsProcessingTuning();

    TreeNode* load_node             = nullptr;
    TreeNode* store_node            = nullptr;
    std::tie(load_node, store_node) = execPlan.get_load_store_nodes();

    const bool have_load_spirv_cb   = load_node->loadOps && load_node->loadOps->has_spirv();
    const bool have_store_spirv_cb  = store_node->storeOps && store_node->storeOps->has_spirv();
    const CallbackType load_cbtype  = load_node->GetCallbackType();
    const CallbackType store_cbtype = store_node->GetCallbackType();

    for(size_t i = 0; i < execPlan.execSeq.size(); ++i)
    {
        auto& node = execPlan.execSeq[i];

        // This loop is building kernels that don't need to run
        // legacy callbacks.  But the compilation needs to know about
        // the case where the kernel works with complex elements but
        // the load or store SPIR-V callback works with reals.
        CallbackType cbtype_real = CallbackType::NONE;
        if(node == load_node && have_load_spirv_cb && load_cbtype != CallbackType::NONE)
            cbtype_real = load_cbtype;
        else if(node == store_node && have_store_spirv_cb && store_cbtype != CallbackType::NONE)
            cbtype_real = store_cbtype;

        node->compiledKernel = RTCKernel::runtime_compile(
            node->getLeafNode(), execPlan.deviceProp.gcnArchName, kernel_name, cbtype_real);

        // Log kernel name when tuning
        if(is_tuning)
        {
            TuningBenchmarker::GetSingleton().GetPacket()->kernel_names[i] = kernel_name;
            if(LOG_TUNING_ENABLED())
                (*LogSingleton::GetInstance().GetTuningOS())
                    << "kernel: " << kernel_name << std::endl;
        }
    }

    // Legacy callbacks require a separately-compiled kernel, and are
    // only possible on plans that don't use planar format for input
    // or output, and that don't already use JIT callbacks.
    // gfx1250 hotswap fails with function pointer callbacks, so they
    // can't work there either.
    const bool need_legacy_callbacks
        = !array_type_is_planar(load_node->inArrayType)
          && !array_type_is_planar(store_node->outArrayType) && !have_load_spirv_cb
          && !have_store_spirv_cb && strncmp(execPlan.deviceProp.gcnArchName, "gfx1250", 7) != 0;

    // Only spend time compiling legacy callback kernel if it's
    // possible for it to be called
    if(need_legacy_callbacks && !is_tuning)
    {
        load_node->compiledKernelWithCallbacks
            = RTCKernel::runtime_compile(load_node->getLeafNode(),
                                         execPlan.deviceProp.gcnArchName,
                                         kernel_name,
                                         load_node->GetCallbackType());

        if(store_node != load_node)
        {
            store_node->compiledKernelWithCallbacks
                = RTCKernel::runtime_compile(store_node->getLeafNode(),
                                             execPlan.deviceProp.gcnArchName,
                                             kernel_name,
                                             store_node->GetCallbackType());
        }
    }

    // All of the compilations are started in parallel (via futures),
    // so resolve the futures now.  That ensures that the plan is
    // ready to run as soon as the caller gets the plan back.
    for(auto& node : execPlan.execSeq)
    {
        if(node->compiledKernel.valid())
            node->compiledKernel.get();
        if(node->compiledKernelWithCallbacks.valid())
            node->compiledKernelWithCallbacks.get();
    }
}

// Input a node, get the representative prob-token as the key of solution-map
void GetNodeToken(const TreeNode& probNode, std::string& min_token, std::string& full_token)
{
    // min_token: consider only length, precision, placement, complex/real,
    //             and direction for real-trans (R2C/C2R)
    // full_token: consider batch, dist, stride, offset, direction for complex
    // When searching solution, looking for full-match first, and then min-match

    // if this is a leaf-node TRANSPOSE, call_back or others with external-kernel = false
    // currently we don't tune it, but still need to put an entry in the map. So we
    // set a pre-defined token
    if(probNode.isLeafNode() && probNode.GetKernelKey() == FMKey::EmptyFMKey())
    {
        min_token = full_token = solution_map::LEAFNODE_TOKEN_BUILTIN_KERNEL;
        return;
    }

    std::string token = ComputeSchemeIsAProblem(probNode.scheme)
                            ? ("")
                            : (PrintKernelSchemeAbbr(probNode.scheme) + "_");

    // Solutions are keyed on complex length.  So for C2R transforms,
    // use the output length to search for solutions.
    auto& probLength = (array_type_is_complex(probNode.inArrayType)
                        && probNode.outArrayType == rocfft_array_type_real)
                           ? probNode.outputLength
                           : probNode.length;
    for(size_t i = 0; i < probNode.dimension; ++i)
        token += std::to_string(probLength[i]) + "_";

    std::string precision_str;
    if(probNode.precision == rocfft_precision_single)
        precision_str = "sp_";
    else if(probNode.precision == rocfft_precision_double)
        precision_str = "dp_";
    else if(probNode.precision == rocfft_precision_half)
        precision_str = "half_";
    else
        throw std::runtime_error("tree node has invalid precision");

    token += precision_str;
    token += (probNode.placement == rocfft_placement_inplace) ? "ip_" : "op_";

    bool is_real_trans = ((probNode.inArrayType == rocfft_array_type_real)
                          || (probNode.outArrayType == rocfft_array_type_real));
    bool is_fwd        = (probNode.direction == -1);

    if(is_real_trans)
    {
        token += "real_";
        token += (is_fwd) ? "fwd" : "bwd";
        min_token = token;
    }
    else
    {
        token += "complex";
        min_token = token;
        token += (is_fwd) ? "_fwd" : "_bwd";
    }

    token += "_batch_" + std::to_string(probNode.batch);

    token += "_istride";
    for(size_t i = 0; i < probNode.inStride.size(); ++i)
        token += "_" + std::to_string(probNode.inStride[i]);

    token += "_ostride";
    for(size_t i = 0; i < probNode.outStride.size(); ++i)
        token += "_" + std::to_string(probNode.outStride[i]);

    token += "_idist_" + std::to_string(probNode.iDist);
    token += "_odist_" + std::to_string(probNode.oDist);
    token += "_ioffset_" + std::to_string(probNode.iOffset);
    token += "_ooffset_" + std::to_string(probNode.oOffset);

    full_token = token;
}

// generate all possible keys from a root problem, try them all to find a solution.
void GenerateProbKeys(const TreeNode& probNode, std::vector<ProblemKey>& possibleKeys)
{
    possibleKeys.clear();

    std::string min_token;
    std::string full_token;
    std::string archName = get_arch_name(probNode.deviceProp);
    GetNodeToken(probNode, min_token, full_token);

    for(auto arch : {archName, std::string("any")})
    {
        for(auto prob_token : {full_token, min_token})
        {
            ProblemKey problemKey(arch, prob_token);
            possibleKeys.push_back(problemKey);
        }
    }
}

// recursively apply the solutions (breadth-first)
// return: A pointer of a sub-scheme-tree
// If solution is a kernel, append the kernel_key to the output vector
std::unique_ptr<SchemeTree>
    RecursivelyApplySol(const ProblemKey& problemKey, ExecPlan& execPlan, size_t sol_option)
{
    auto& sol_map_single = solution_map::get_solution_map();
    if(!sol_map_single.has_solution_node(problemKey, sol_option))
        return nullptr;

    std::string  arch     = problemKey.arch;
    SolutionNode sol_node = sol_map_single.get_solution_node(problemKey, sol_option);

    // it is a dummy solution.
    if(sol_node.using_scheme == CS_NONE)
    {
        if(LOG_TRACE_ENABLED())
            (*LogSingleton::GetInstance().GetTraceOS())
                << "found a dummy root-solution(" << arch << ", " << problemKey.probToken << ")"
                << std::endl;
        return nullptr;
    }

    std::unique_ptr<SchemeTree> curScheme
        = std::make_unique<SchemeTree>(SchemeTree(sol_node.using_scheme));

    if(sol_node.sol_node_type == SOL_INTERNAL_NODE)
    {
        if(sol_node.solution_childnodes.empty())
            return nullptr;

        // we stick to the current arch same as the root's problemkey
        // e.g even we are in gfx908, but if the found root solution is in "any" map,
        // then we should keep looking-up the "any" map
        for(auto& child_node : sol_node.solution_childnodes)
        {
            ProblemKey probKey(arch, child_node.child_token);
            auto childScheme = RecursivelyApplySol(probKey, execPlan, child_node.child_option);
            if(!childScheme)
                return nullptr;

            curScheme->numKernels += childScheme->numKernels;
            curScheme->children.emplace_back(std::move(childScheme));
        }
    }
    // SOL_LEAF_NODE
    else if(sol_node.sol_node_type == SOL_LEAF_NODE)
    {
        // a leaf node should have exactly one child sol-node (SOL_KERNEL_ONLY or SOL_BUILTIN_KERNEL)
        if(sol_node.solution_childnodes.size() != 1)
            return nullptr;

        std::string& kernel_token   = sol_node.solution_childnodes[0].child_token;
        size_t       kernel_option  = sol_node.solution_childnodes[0].child_option;
        bool         tunable_kernel = (kernel_token != solution_map::KERNEL_TOKEN_BUILTIN_KERNEL);

        // When tuning, we're running through each bench
        // so we use the elaborated token (_leafnode_id_phase_id)
        if(TuningBenchmarker::GetSingleton().IsProcessingTuning() && tunable_kernel)
        {
            auto tuningPacket          = TuningBenchmarker::GetSingleton().GetPacket();
            int  curr_tuning_node_id   = tuningPacket->tuning_node_id;
            int  curr_tuning_phase     = tuningPacket->tuning_phase;
            int  curr_tuning_config_id = tuningPacket->current_ssn;

            // replacing the tuning target kernel_token to the candidate version
            size_t cur_leaf_node_id = execPlan.solution_kernels.size();
            kernel_token += "_leafnode_" + std::to_string(cur_leaf_node_id);

            if(cur_leaf_node_id == (size_t)curr_tuning_node_id)
            {
                // if this kernel is the one we're tuning, then we set the testing phase and
                // config_id
                kernel_token += "_phase_" + std::to_string(curr_tuning_phase);
                kernel_option = curr_tuning_config_id;
            }
            else
            {
                // if the kernel is not the tuning target: we should fix the kernel to the current
                // winner
                int curWinnerPhase = tuningPacket->winner_phases[cur_leaf_node_id];
                int curWinnerID    = tuningPacket->winner_ids[cur_leaf_node_id];

                kernel_token += "_phase_" + std::to_string(curWinnerPhase);
                kernel_option = curWinnerID;
            }
        }

        ProblemKey probKey_kernel(arch, kernel_token);
        if(!sol_map_single.has_solution_node(probKey_kernel, kernel_option))
            return nullptr;

        // get the kernel of this leaf node, be sure to pick the right kernel option
        SolutionNode& kernel_node = sol_map_single.get_solution_node(probKey_kernel, kernel_option);
        execPlan.solution_kernels.push_back(kernel_node.kernel_key);
        curScheme->numKernels = 1;

        // Keep the references, and after buffer-assignment and collapse-batch-dim,
        // we can save some info back to the kernel-configurations
        if(TuningBenchmarker::GetSingleton().IsProcessingTuning())
        {
            execPlan.sol_kernel_configs.push_back(&(kernel_node.kernel_key.kernel_config));
        }

        if(LOG_TRACE_ENABLED())
        {
            (*LogSingleton::GetInstance().GetTraceOS())
                << "found the kernel solution(" << arch << ", " << kernel_token
                << ") with option: " << kernel_option << std::endl;
        }
    }
    // we shouldn't handle any SOL_KERNEL_ONLY directly
    else
    {
        throw std::runtime_error("Tree-Decomposition in solution map is invalid");
        return nullptr;
    }

    // if here, means we've found valid solutions of all sub-probs
    if(LOG_TRACE_ENABLED())
    {
        (*LogSingleton::GetInstance().GetTraceOS())
            << "found solution for problemKey(" << problemKey.arch << ", " << problemKey.probToken
            << ") with option: " << sol_option << std::endl;
    }
    if(LOG_TUNING_ENABLED())
    {
        (*LogSingleton::GetInstance().GetTuningOS())
            << "[SolToken]: " << problemKey.probToken << std::endl;
    }

    return curScheme;
}

std::unique_ptr<SchemeTree> ApplySolution(ExecPlan& execPlan)
{
    std::vector<ProblemKey>     possibleKeys;
    std::unique_ptr<SchemeTree> rootNodeScheme = nullptr;
    GenerateProbKeys(*(execPlan.rootPlan), possibleKeys);

    for(const auto& probKey : possibleKeys)
    {
        // found a valid solution-tree-decomposition
        rootNodeScheme = RecursivelyApplySol(probKey, execPlan, 0);
        if(rootNodeScheme)
            break;

        execPlan.solution_kernels = EmptyFMKeyVec;
    }

    return rootNodeScheme;
}

void ProcessNode(ExecPlan& execPlan)
{
    SchemeTree* rootScheme = (execPlan.rootScheme) ? execPlan.rootScheme.get() : nullptr;
    bool        noSolution = (rootScheme == nullptr);

    execPlan.rootPlan->RecursiveBuildTree(rootScheme);

    assert(execPlan.rootPlan->length.size() == execPlan.rootPlan->inStride.size());
    assert(execPlan.rootPlan->length.size() == execPlan.rootPlan->outStride.size());

    // collect leaf-nodes to execSeq and fuseShims
    execPlan.rootPlan->CollectLeaves(execPlan.execSeq, execPlan.fuseShims);

    if(noSolution)
    {
        CheckFuseShimForArch(execPlan);
        OrderFuseShims(execPlan.execSeq, execPlan.fuseShims);
    }

    // initialize root plan input/output location if not already done
    if(execPlan.rootPlan->obOut == OB_UNINIT)
        execPlan.rootPlan->obOut = OB_USER_OUT;
    if(execPlan.rootPlan->obIn == OB_UNINIT)
        execPlan.rootPlan->obIn
            = execPlan.rootPlan->placement == rocfft_placement_inplace ? OB_USER_OUT : OB_USER_IN;

    // guarantee min buffers but possible less fusions
    // execPlan.assignOptStrategy = rocfft_optimize_min_buffer;
    // starting from ABT
    execPlan.assignOptStrategy = rocfft_optimize_balance;
    // try to use all buffer to get most fusion
    //execPlan.assignOptStrategy = rocfft_optimize_max_fusion;
    AssignmentPolicy policy;
    policy.AssignBuffers(execPlan);

    if(TuningBenchmarker::GetSingleton().IsProcessingTuning() == false)
    {
        // Apply the fusion after buffer, strides are assigned
        execPlan.rootPlan->ApplyFusion();

        // collect the execSeq since we've fused some kernels
        execPlan.rootPlan->CollectLeaves(execPlan.execSeq, execPlan.fuseShims);
    }

    // So we also need to update the whole tree including internal nodes
    // NB: The order matters: assign param -> fusion -> refresh internal node param
    execPlan.rootPlan->RefreshTree();

    // add padding if necessary
    policy.PadPlan(execPlan);

    // Collapse high dims on leaf nodes where possible
    execPlan.rootPlan->CollapseContiguousDims();

    // Check the buffer, param and tree integrity, Note we do this after fusion
    // rootScheme might be nullptr and solution_kernels might be empty (when no solution)
    // if has solution, will also check if it's valid
    execPlan.rootPlan->SanityCheck(rootScheme, execPlan.solution_kernels);

    // get workBufSize..
    size_t tmpBufSize       = 0;
    size_t cmplxForRealSize = 0;
    size_t blueSize         = 0;
    size_t chirpSize        = 0;
    execPlan.rootPlan->DetermineBufferMemory(tmpBufSize, cmplxForRealSize, blueSize, chirpSize);

    if(execPlan.rootPlan->loadOps && execPlan.rootPlan->loadOps->enabled())
    {
        // Load ops happen on first node that reads input
        auto load_node = std::find_if(
            execPlan.execSeq.begin(), execPlan.execSeq.end(), [&execPlan](TreeNode* node) {
                return node->obIn == execPlan.rootPlan->obIn;
            });
        (*load_node)->loadOps = execPlan.rootPlan->loadOps;
    }

    if(execPlan.rootPlan->storeOps && execPlan.rootPlan->storeOps->enabled())
    {
        // Store ops happen on last node of the plan that writes
        // output
        auto store_node = std::find_if(
            execPlan.execSeq.rbegin(), execPlan.execSeq.rend(), [&execPlan](TreeNode* node) {
                return node->obOut == execPlan.rootPlan->obOut;
            });
        (*store_node)->storeOps = execPlan.rootPlan->storeOps;
    }

    // compile kernels for applicable nodes
    RuntimeCompilePlan(execPlan);

    execPlan.workBufSize      = tmpBufSize + cmplxForRealSize + blueSize + chirpSize;
    execPlan.tmpWorkBufSize   = tmpBufSize;
    execPlan.copyWorkBufSize  = cmplxForRealSize;
    execPlan.blueWorkBufSize  = blueSize;
    execPlan.chirpWorkBufSize = chirpSize;
}

void PrintNode(rocfft_ostream& os, const ExecPlan& execPlan, const int indent)
{
    std::string indentStr;
    int         i = indent;
    while(i--)
        indentStr += "    ";

    os << indentStr
       << "**********************************************************************"
          "*********"
       << std::endl;

    const size_t N = product(execPlan.rootPlan->length.begin(), execPlan.rootPlan->length.end())
                     * execPlan.rootPlan->batch;
    os << indentStr << "Work buffer size: " << execPlan.workBufSize << std::endl;
    os << indentStr << "Work buffer ratio: " << (double)execPlan.workBufSize / (double)N
       << std::endl;
    os << indentStr << "Assignment strategy: " << PrintOptimizeStrategy(execPlan.assignOptStrategy)
       << std::endl;

    execPlan.rootPlan->Print(os, indent);

    os << indentStr << "GridParams\n";
    for(const auto& gp : execPlan.gridParam)
    {
        os << indentStr << "  b[" << gp.b_x << "," << gp.b_y << "," << gp.b_z << "] wgs["
           << gp.wgs_x << "," << gp.wgs_y << "," << gp.wgs_z << "], dy_lds bytes " << gp.lds_bytes
           << "\n";
    }
    os << indentStr << "End GridParams\n";

    os << indentStr
       << "======================================================================"
          "========="
       << std::endl
       << std::endl;
}
