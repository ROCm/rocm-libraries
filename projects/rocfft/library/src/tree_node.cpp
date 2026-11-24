// Copyright (C) 2020 - 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "tree_node.h"
#include "../../shared/arithmetic.h"
#include "../../shared/precision_type.h"
#include "../../shared/ptrdiff.h"
#include "function_pool.h"
#include "kernel_launch.h"
#include "logging.h"
#include "plan.h"
#include "repo.h"
#include "rocfft_mpi.h"
#include "twiddles.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <thread>

SchemeTreeVec EmptySchemeTreeVec;
SchemeVec     EmptySchemeVec;

struct rocfft_mp_request_t
{
#ifdef ROCFFT_MPI_ENABLE
    rocfft_mp_request_t(const MPI_Request& req)
        : mpi_request(req)
    {
    }
    MPI_Request mpi_request;
#endif
};

TreeNode::~TreeNode()
{
    if(twiddles)
    {
        if(scheme == CS_KERNEL_2D_SINGLE)
            Repo::ReleaseTwiddle2D(twiddles);
        else
            Repo::ReleaseTwiddle1D(twiddles);
        twiddles = nullptr;
    }
    if(twiddles_large)
    {
        Repo::ReleaseTwiddle1D(twiddles_large);
        twiddles_large = nullptr;
    }
    if(twiddles_off_dim)
    {
        Repo::ReleaseTwiddle1D(twiddles_off_dim);
        twiddles_off_dim = nullptr;
    }
    if(twiddles_pp)
    {
        Repo::ReleaseTwiddlePP(twiddles_pp);
        twiddles_pp = nullptr;
    }
    if(chirp)
    {
        Repo::ReleaseChirp(chirp);
        chirp = nullptr;
    }
}

NodeLayouts::NodeLayouts(data_set_t input, data_set_t output)
    : layouts{std::move(input), std::move(output)}
{
    if(!length_rank() || !input_layout().get_batch_rank()
       || !input_layout().is_dimensionally_consistent_with(output_layout())
       || !input_layout().same_batch_range(output_layout()))
        throw std::invalid_argument("Incompatible input and output node axes");
    if(!input_layout().has_precision() || !output_layout().has_precision()
       || input_layout().get_precision() != output_layout().get_precision())
        throw std::invalid_argument("Incompatible input and output node precision");
}

static size_t layout_index(io_data_label io)
{
    switch(io)
    {
    case io_data_label::INPUT:
        return 0;
    case io_data_label::OUTPUT:
        return 1;
    default:
        throw std::invalid_argument("Invalid node layout label");
    }
}

const data_set_t& NodeLayouts::layout_for(io_data_label io) const
{
    return layouts[layout_index(io)];
}

data_set_t& NodeLayouts::mutable_layout_for(io_data_label io)
{
    return layouts[layout_index(io)];
}

rocfft_array_type NodeLayouts::input_array_type() const
{
    return input_layout().has_array_type() ? input_layout().get_array_type()
                                           : rocfft_array_type_unset;
}

rocfft_array_type NodeLayouts::output_array_type() const
{
    return output_layout().has_array_type() ? output_layout().get_array_type()
                                            : rocfft_array_type_unset;
}

NodeMetaData::NodeMetaData(data_set_t input, data_set_t output, TreeNode* refNode)
    : NodeLayouts(std::move(input), std::move(output))
{
    if(refNode)
    {
        direction         = refNode->direction;
        rootTransformType = refNode->GetRootPlanTransformType();
        deviceProp        = refNode->deviceProp;
    }
}

bool NodeMetaData::is_using_default_contiguous_layout_for(io_data_label io) const
{
    const auto& layout = layout_for(io);
    size_t      stride = 1;
    for(size_t axis = 0; axis < layout.get_full_rank(); ++axis)
    {
        if(layout.axis_span(axis) != 1 && layout.axis_stride(axis) != stride)
            return false;
        stride *= layout.axis_span(axis);
    }
    return true;
}

void TreeNode::reset_layout(io_data_label io, const data_set_t& layout)
{
    mutable_layout_for(io).reset_inbuffer(layout);
}

void TreeNode::set_strides(io_data_label io, std::span<const size_t> strides)
{
    mutable_layout_for(io).set_strides_and_distances(strides);
}

void TreeNode::set_strides(io_data_label io, const data_set_t& source)
{
    auto& layout = mutable_layout_for(io);
    if(layout.get_full_rank() != source.get_full_rank())
        throw std::invalid_argument("Wrong number of strides and distances for node");
    for(size_t axis = 0; axis < layout.get_full_rank(); ++axis)
        layout.set_axis_stride(axis, source.axis_stride(axis));
}

void TreeNode::set_axis_stride(io_data_label io, size_t axis, size_t stride)
{
    mutable_layout_for(io).set_axis_stride(axis, stride);
}

void TreeNode::set_array_type_and_offsets(io_data_label                io,
                                          rocfft_array_type            type,
                                          const std::array<size_t, 2>& offsets)
{
    mutable_layout_for(io).set_array_type_and_offsets(type, offsets);
}

void TreeNode::set_array_type(io_data_label io, rocfft_array_type type)
{
    auto&      layout = mutable_layout_for(io);
    const auto first
        = layout.get_offset(layout.num_planes() == 2 ? data_part::REAL : data_part::ALL);
    const auto second = array_type_is_planar(type) && layout.num_planes() == 2
                            ? layout.get_offset(data_part::IMAGINARY)
                            : 0;
    layout.set_array_type_and_offsets(type, {first, second});
}

data_set_t TreeNode::execution_layout_for(io_data_label io) const
{
    auto layout = layout_for(io);
    if(inner_batch_layout)
    {
        const std::array<size_t, 2> order{1, 0};
        layout.reorder_axes(order, axis_scope::batch_only);
    }
    if(input_preprocessed && io == io_data_label::INPUT)
        return layout.with_axis_span(0, output_length(0) / 2);
    return layout;
}

bool LeafNode::CreateLargeTwdTable()
{
    if(large1D != 0)
    {
        std::tie(twiddles_large, twiddles_large_size)
            = Repo::GetTwiddles1D(large1D, 0, get_precision(), deviceProp, largeTwdBase, false, {});
    }

    return true;
}

size_t LeafNode::GetTwiddleTableLength()
{
    // length used by twiddle table is length[0] by default
    // could be override by some special schemes
    return input_length(0);
}

FMKey LeafNode::GetKernelKey() const
{
    if(!externalKernel)
        return FMKey::EmptyFMKey();

    return TreeNode::GetKernelKey();
}

void LeafNode::GetKernelFactors()
{
    auto kernel   = GetKernel();
    kernelFactors = kernel.factors;
}

void LeafNode::GetKernelPartialPassFactors()
{
    auto kernel     = GetKernel();
    kernelFactorsPP = std::vector<size_t>(kernel.pp_params.pp_factors_curr.begin(),
                                          kernel.pp_params.pp_factors_curr.end());

    switch(ppOffDim)
    {
    case 0: // work along x will be split between y and z
    {
        throw std::runtime_error(
            "GetKernelPartialPassFactors: partial-passes along x not currently supported");
        break;
    }
    case 1: // work along y will be split between x and z
    {
        std::stringstream msg;
        std::stringstream factors_msg;

        msg << "work in the off-dimension = ";

        factors_msg << "radix-(";
        for(const auto factor : kernelFactorsPP)
            factors_msg << factor << ",";
        factors_msg.seekp(-1, std::ios_base::end);
        factors_msg << ") pass(es)";

        auto root_transform_type = GetRootPlanTransformType();

        if(scheme == CS_KERNEL_STOCKHAM_PP)
        {

            if(root_transform_type == rocfft_transform_type_real_inverse)
                msg << "local data transposition + " << factors_msg.str() << ".";
            else
                msg << factors_msg.str() << " + Hadamard product with twiddle factors.";
        }
        if(scheme == CS_KERNEL_STOCKHAM_PP_BLOCK_CC)
        {
            if(root_transform_type == rocfft_transform_type_real_inverse)
                msg << factors_msg.str() << " + Hadamard product with twiddle factors.";
            else
                msg << "local data transposition + " << factors_msg.str() << ".";
        }

        msg << "\n";

        comments.push_back(msg.str());

        break;
    }
    case 2: // work along z will be split between x and y
    {
        // x row fft + partial pass along z
        // partial pass along z + y col fft
        throw std::runtime_error(
            "GetKernelPartialPassFactors: partial-passes along z not currently supported");
        break;
    }
    default:
        throw std::runtime_error("Invalid off-dimension for partial pass");
    }
}

bool LeafNode::KernelCheck(std::vector<FMKey>& kernel_keys)
{
    if(!externalKernel)
    {
        // such as solutions kernels for 2D_RTRT or 1D_CRT, the "T" kernel is not an external one
        // so in the solution map we will keep it as a empty key. By storing and checking the emptykey,
        // we can increase the reilability of solution map.
        if(!kernel_keys.empty())
        {
            if(LOG_TRACE_ENABLED())
                (*LogSingleton::GetInstance().GetTraceOS())
                    << "solution kernel is an built-in kernel" << std::endl;

            // kernel_key from solution map should be an EmptyFMKey for a built-in kernel
            if(kernel_keys.front() != FMKey::EmptyFMKey())
                return false;
            kernel_keys.erase(kernel_keys.begin());
        }
        return true;
    }

    specified_key = nullptr;
    if(!kernel_keys.empty())
    {
        FMKey assignedKey = kernel_keys.front();
        kernel_keys.erase(kernel_keys.begin());

        // check if the assigned key is consistent with the node information
        if((input_length(0) != assignedKey.lengths[0])
           || (length_rank() == 2 && input_length(1) != assignedKey.lengths[1])
           || (get_precision() != assignedKey.precision) || (scheme != assignedKey.scheme)
           || (ebtype != assignedKey.kernel_config.ebType))
        {
            if(LOG_TRACE_ENABLED())
                (*LogSingleton::GetInstance().GetTraceOS())
                    << "solution kernel keys are invalid: key properties != node's properties"
                    << std::endl;
            return false;
        }
        else
        {
            // get sbrc_trans_type from assignedKey (for sbrc)
            sbrcTranstype = assignedKey.sbrcTrans;

            pool.add_new_kernel(assignedKey);
            specified_key = std::make_unique<FMKey>(assignedKey);
        }
    }

    // get the final key and check if we have the kernel.
    // Note that the check is trivial if we are using "specified_key"
    // since we definitly have the kernel, but not trivial if it's the auto-gen key
    if(!HasKernel())
        return false;

    GetKernelFactors();

    if(isPartialPassEnabled())
        GetKernelPartialPassFactors();

    auto kernel = GetKernel();
    dir2regMode = (kernel.direct_to_from_reg) ? DirectRegType::TRY_ENABLE_IF_SUPPORT
                                              : DirectRegType::FORCE_OFF_OR_NOT_SUPPORT;

    return true;
}

void LeafNode::SanityCheck(SchemeTree* solution_scheme, std::vector<FMKey>& kernels_keys)
{
    if(!KernelCheck(kernels_keys))
        throw std::runtime_error("Kernel not found or mismatches node (solution map issue)");

    TreeNode::SanityCheck(solution_scheme, kernels_keys);
}

void LeafNode::Print(rocfft_ostream& os, int indent) const
{
    TreeNode::Print(os, indent);

    std::string indentStr;
    while(indent--)
        indentStr += "    ";

    os << indentStr.c_str() << "Leaf-Node: external-kernel configuration: ";
    indentStr += "    ";
    os << "\n" << indentStr.c_str() << "workgroup_size: " << wgs;
    os << "\n" << indentStr.c_str() << "trans_per_block: " << bwd;
    os << "\n" << indentStr.c_str() << "radices: [ ";
    for(size_t i = 0; i < kernelFactors.size(); i++)
    {
        os << kernelFactors[i] << " ";
    }
    os << "]\n";
}

bool LeafNode::CreateDevKernelArgs()
{
    return devKernArg.create(kernelView);
}

bool LeafNode::CreateDeviceResources()
{
    if(NeedsChirp())
    {
        std::tie(chirp, chirp_size)
            = Repo::GetChirp(blue->get_transform_length(), get_precision(), deviceProp);
    }

    if(need_twd_table)
    {
        if(!twd_no_radices)
            GetKernelFactors();
        size_t twd_len                    = GetTwiddleTableLength();
        std::tie(twiddles, twiddles_size) = Repo::GetTwiddles1D(twd_len,
                                                                GetTwiddleTableLengthLimit(),
                                                                get_precision(),
                                                                deviceProp,
                                                                0,
                                                                twd_attach_halfN,
                                                                kernelFactors);
    }

    return CreateLargeTwdTable();
}

bool LeafNode::CreatePartialPassDeviceResources(size_t off_dim_length)
{
    twd_attach_halfN = (ebtype != EmbeddedType::NONE);

    // Create twiddle tables for partial pass along ppOffDim
    std::tie(twiddles_off_dim, twiddles_off_dim_size)
        = Repo::GetTwiddles1D(product(kernelFactorsPP.begin(), kernelFactorsPP.end()),
                              GetTwiddleTableLengthLimit(),
                              get_precision(),
                              deviceProp,
                              0,
                              twd_attach_halfN,
                              kernelFactorsPP);
    std::tie(twiddles_pp, twiddles_pp_size)
        = Repo::GetTwiddlesPP(off_dim_length, get_precision(), deviceProp);

    return LeafNode::CreateDeviceResources();
}

void LeafNode::SetupGridParam(GridParam& gp)
{
    // derived classes setup the gp (bwd, wgs, lds, padding), funPtr
    SetupGridParam_internal(gp);

    auto key = GetKernelKey();

    // common: sum up the value;
    gp.lds_bytes = lds * complex_type_size(get_precision());
    if(scheme == CS_KERNEL_STOCKHAM && ebtype == EmbeddedType::NONE)
    {
        if(pool.has_function(key))
        {
            // NB:
            // Special case on specific arch:
            // For some cases using hald_lds, finer tuning(enlarge) dynamic
            // lds allocation size affects occupancy without changing the
            // kernel code. It is a middle solution between perf and code
            // consistency. Eventually, we need better solution arch
            // specific.
            bool double_half_lds_alloc = false;
            if(is_device_gcn_arch(deviceProp, "gfx90a")
               && (kernelView.lengths()[0] == 343 || kernelView.lengths()[0] == 49))
            {
                double_half_lds_alloc = true;
            }

            auto kernel = pool.get_kernel(key);
            if(kernel.half_lds && (!double_half_lds_alloc))
                gp.lds_bytes /= 2;
        }
    }
    if(scheme == CS_KERNEL_STOCKHAM_BLOCK_CC)
    {
        // SBCC support half-lds conditionally
        if((dir2regMode == DirectRegType::TRY_ENABLE_IF_SUPPORT) && (ebtype == EmbeddedType::NONE)
           && pool.has_function(key))
        {
            auto kernel = pool.get_kernel(key);
            if(kernel.half_lds)
                gp.lds_bytes /= 2;
        }
    }

    if(scheme == CS_KERNEL_STOCKHAM_BLOCK_CC || scheme == CS_KERNEL_STOCKHAM_PP_BLOCK_CC)
    {
        auto apply_large_twd = (largeTwdBase > 0 && ltwdSteps > 0);
        if(apply_large_twd && largeTwdBase < 8)
        {
            // append twiddle table to dynamic lds
            gp.lds_bytes += twiddles_large_size;
        }
    }
    // NB:
    //   SBCR / SBRC are not able to use half-lds due to both of them can't satisfy dir-to/from-registers at them same time.

    // Confirm that the requested LDS bytes will fit into what the
    // device can provide.  If it can't, we've made a mistake in our
    // computation somewhere.
    if(gp.lds_bytes > deviceProp.sharedMemPerBlock)
        throw std::runtime_error(std::to_string(gp.lds_bytes)
                                 + " bytes of LDS requested, but device only provides "
                                 + std::to_string(deviceProp.sharedMemPerBlock));
}

/*****************************************************
 * CS_KERNEL_TRANSPOSE
 * CS_KERNEL_TRANSPOSE_XY_Z
 * CS_KERNEL_TRANSPOSE_Z_XY
 *****************************************************/

// grid params are set up by RTC
void TransposeNode::SetupGridParam_internal(GridParam& gp) {}

TreeNode::OutputAxisOrder TransposeNode::PackedOutputOrder(ComputeScheme scheme)
{
    switch(scheme)
    {
    case CS_KERNEL_TRANSPOSE:
    case CS_KERNEL_TRANSPOSE_XY_Z:
        // XY_Z builders already exchange Y and Z in the node's input axes.
        return OutputAxisOrder::SWAP_01;
    case CS_KERNEL_TRANSPOSE_Z_XY:
        return OutputAxisOrder::ROTATE_LEFT_3;
    default:
        return OutputAxisOrder::IDENTITY;
    }
}

void TreeNode::PermuteOutputAxes(OutputAxisOrder order, std::span<size_t> axes)
{
    switch(order)
    {
    case OutputAxisOrder::IDENTITY:
        break;
    case OutputAxisOrder::SWAP_01:
        std::swap(axes[0], axes[1]);
        break;
    case OutputAxisOrder::ROTATE_LEFT_3:
        std::rotate(axes.begin(), axes.begin() + 1, axes.begin() + 3);
        break;
    }
}

void LeafNode::BuildKernelView()
{
    // Preserve the old division between kernel length axes and axes whose
    // transforms can be treated as batches. In particular, partial passes
    // and the multi-kernel fused Bluestein stages use fixed argument axes.
    size_t pinned_rank = data_rank();
    switch(scheme)
    {
    case CS_KERNEL_STOCKHAM:
    case CS_KERNEL_STOCKHAM_BLOCK_CC:
        if(GetBluesteinType() != BT_MULTI_KERNEL_FUSED)
            pinned_rank = scheme == CS_KERNEL_STOCKHAM ? 1 : 2;
        break;
    case CS_KERNEL_R_TO_CMPLX:
    case CS_KERNEL_R_TO_CMPLX_TRANSPOSE:
    case CS_KERNEL_CMPLX_TO_R:
    case CS_KERNEL_TRANSPOSE_CMPLX_TO_R:
        pinned_rank = std::min(pinned_rank, length_rank());
        break;
    default:
        break;
    }

    const auto batch_rank = input_layout().get_full_rank() - pinned_rank;
    const auto project    = [&](const data_set_t& source) {
        data_set_t layout;
        layout.len_axes.resize(pinned_rank);
        layout.batch_axes.resize(batch_rank);
        for(size_t axis = 0; axis < layout.get_full_rank(); ++axis)
        {
            // Distance-one CC uses the reverse order of its two batch axes.
            const auto source_axis = inner_batch_layout && axis >= 1 ? 3 - axis : axis;
            layout[axis] = {0, source.axis_span(source_axis), source.axis_stride(source_axis)};
        }
        return layout;
    };
    std::array layouts{project(input_layout()), project(output_layout())};
    auto& [in, out] = layouts;
    in.set_array_type(inArrayType);
    in.set_precision(precision);
    out.set_array_type(outArrayType);
    out.set_precision(precision);
    if(batch_rank > 1)
    {
        const bool packed = legacyOutputOrder != OutputAxisOrder::IDENTITY;
        if(packed)
        {
            // AIFFT-591 preserved the old eligibility test for these fusions.
            // Only the spans (not the output strides) are temporarily permuted.
            std::array<size_t, 3> spans;
            const auto            count = std::min(spans.size(), data_rank());
            for(size_t axis = 0; axis < count; ++axis)
                spans[axis] = out.axis_span(axis);
            PermuteOutputAxes(legacyOutputOrder, {spans.data(), count});
            for(size_t axis = 0; axis < count; ++axis)
                out[axis].upper = spans[axis];
        }
        data_set_t::compress_batch_axes_consistently_in(layouts, true);
        if(packed)
            for(size_t axis = 0; axis < out.get_full_rank() - 1; ++axis)
                out[axis].upper = in[axis].upper;
    }

    auto&      view = kernelView;
    const auto rank = in.get_full_rank() - 1;
    if(rank >= KERN_ARGS_ARRAY_WIDTH)
        throw std::runtime_error("too many dimensions for kernel argument buffer");
    view.rank  = rank;
    view.batch = in[rank].logical_span();
    view.iDist = in[rank].inbuffer_stride;
    view.oDist = out[rank].inbuffer_stride;
    for(size_t axis = 0; axis < rank; ++axis)
    {
        view.input_lengths[axis]  = in[axis].logical_span();
        view.output_spans[axis]   = out[axis].logical_span();
        view.input_strides[axis]  = in[axis].inbuffer_stride;
        view.output_strides[axis] = out[axis].inbuffer_stride;
    }

    // The 3D fused real transpose also handles 2D plans. A unit axis with
    // an already-present stride does not increase the index width.
    if(scheme == CS_KERNEL_STOCKHAM_R_TO_CMPLX_TRANSPOSE_Z_XY && rank == 2)
    {
        view.input_lengths[2] = view.output_spans[2] = 1;
        view.input_strides[2]                        = view.input_strides[1];
        view.output_strides[2]                       = view.output_strides[0];
        ++view.rank;
    }

    // Base pointer offsets are applied by powX before launch. Include the
    // strides themselves, even when the corresponding axis has unit span.
    const auto last_offset = [](const data_set_t& d) {
        return d.is_empty() ? std::numeric_limits<size_t>::max() : d.max_offset();
    };
    const auto output_offset = last_offset(out);
    view.output_elements     = output_offset + 1;
    auto limit = std::max({last_offset(in), output_offset, in.max_stride(), out.max_stride()});
    const auto fuse_type = GetBluesteinFuseType();
    if(fuse_type != BFT_NONE)
        limit = std::max(limit, blue->get_padded_length());
    if(blue)
    {
        for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
        {
            const auto& conv = blue->get_conv_buf_layout(io);
            if(!conv)
                continue;
            // These two operations skip the chirp stored at the beginning of
            // the convolution buffer. Only axes 2, 3 and the dist are packed.
            const bool skip_chirp
                = (io == io_data_label::INPUT && fuse_type == BFT_INV_CHIRP_MUL
                   && scheme == CS_KERNEL_STOCKHAM_BLOCK_CC)
                  || (io == io_data_label::OUTPUT && fuse_type == BFT_FWD_CHIRP_MUL
                      && scheme == CS_KERNEL_STOCKHAM_BLOCK_RC);
            limit = std::max(limit,
                             last_offset(*conv) + (skip_chirp ? blue->get_padded_length() : 0));
            if(fuse_type != BFT_NONE)
            {
                for(size_t axis = 2; axis < conv->get_len_rank() && axis < 4; ++axis)
                    limit = std::max(limit, (*conv)[axis].inbuffer_stride);
                limit = std::max(limit, conv->distance());
            }
        }
    }
    view.itype = limit > UINT32_MAX ? KIntType::U64 : KIntType::U32;
}

bool TreeNode::IsBluesteinChirpSetup()
{
    // setup nodes must be under a bluestein parent. multi-kernel fused
    // bluestein is an exception to this rule as the first two chirp + padding
    // nodes are under an L1D_CC node.
    if(GetBluesteinType() != BT_MULTI_KERNEL_FUSED
       && (parent == nullptr || parent->scheme != CS_BLUESTEIN))
        return false;
    // bluestein could either be 3-kernel plan (so-called single kernel Bluestein),
    // meaning the first two are setup kernels, or multi-kernel bluestein (fused or non-fused)
    // where only the first is setup
    switch(parent->GetBluesteinType())
    {
    case BluesteinType::BT_NONE:
        return false;
    case BluesteinType::BT_SINGLE_KERNEL:
        return this == parent->childNodes[0].get() || this == parent->childNodes[1].get();
    case BluesteinType::BT_MULTI_KERNEL:
        return this == parent->childNodes[0].get();
    case BluesteinType::BT_MULTI_KERNEL_FUSED:
        return GetBluesteinFuseType() == BFT_FWD_CHIRP;
    }

    throw std::runtime_error("unexpected bluestein plan shape");
}

bool TreeNode::NeedsChirp() const
{
    const auto fuse = GetBluesteinFuseType();
    switch(scheme)
    {
    case CS_KERNEL_STOCKHAM_BLOCK_CC:
        return fuse == BFT_FWD_CHIRP || fuse == BFT_FWD_CHIRP_MUL;
    case CS_KERNEL_STOCKHAM_BLOCK_RC:
        return fuse == BFT_INV_CHIRP_MUL;
    default:
        return false;
    }
}

MultiPlanItem::MultiPlanItem() {}

MultiPlanItem::~MultiPlanItem() {}

std::string MultiPlanItem::PrintBufferPtrOffset(const BufferPtr& ptr, size_t offset)
{
    std::stringstream ss;
    ss << ptr.str() << " offset " << offset << " elems";
    return ss.str();
}

int MultiPlanItem::GetOperationCommTag(size_t multiPlanIdx, size_t opIdx)
{
    // use top half of int for multiPlan index, bottom half for
    // operation index
    int tag = multiPlanIdx;
    tag <<= 16;
    tag |= static_cast<uint16_t>(opIdx);
    return tag;
}

void MultiPlanItem::WaitCommRequests()
{
#ifdef ROCFFT_MPI_ENABLE
    if(comm_requests.empty())
        return;

    std::vector<MPI_Request> mpi_requests;
    mpi_requests.reserve(comm_requests.size());
    for(auto& comm_req : comm_requests)
        mpi_requests.push_back(comm_req.mpi_request);

    std::vector<MPI_Status> mpi_status(mpi_requests.size());
    auto rcmpi = MPI_Waitall(mpi_requests.size(), mpi_requests.data(), mpi_status.data());
    if(rcmpi != MPI_SUCCESS)
        throw std::runtime_error("MPI_Waitall failed: " + std::to_string(rcmpi));
    comm_requests.clear();
#endif
}

#ifdef ROCFFT_MPI_ENABLE
MPI_Comm MultiPlanItem::ActiveMPIComm(rocfft_plan plan) const
{
    if(subcomm)
        return *subcomm;
    else
        return plan->desc.mpi_comm;
}
#endif

void CommPointToPoint::ExecuteAsync(const rocfft_plan                     plan,
                                    void*                                 in_buffer[],
                                    void*                                 out_buffer[],
                                    const rocfft_execution_info_internal& info,
                                    size_t                                multiPlanIdx)
{
    rocfft_scoped_device dev(srcLocation.device);

    if(LOG_PLAN_ENABLED())
    {
        log_plan("CommPointToPoint: " + std::to_string(numElems) + " elems, src "
                 + srcLocation.str() + " -> dst " + destLocation.str() + "\n");
    }

    auto srcWithOffset = ptr_offset(
        srcPtr.get(in_buffer, out_buffer, local_comm_rank, info), srcOffset, precision, arrayType);
    auto destWithOffset = ptr_offset(destPtr.get(in_buffer, out_buffer, local_comm_rank, info),
                                     destOffset,
                                     precision,
                                     arrayType);

    if(srcLocation.comm_rank == destLocation.comm_rank)
    {
        const auto memSize = numElems * element_size(precision, arrayType);
        auto       hiprt   = hipSuccess;
        if(srcLocation.device == destLocation.device)
        {
            hiprt = hipMemcpyAsync(
                destWithOffset, srcWithOffset, memSize, hipMemcpyDeviceToDevice, stream);
        }
        else
        {
            hiprt = hipMemcpyPeerAsync(destWithOffset,
                                       destLocation.device,
                                       srcWithOffset,
                                       srcLocation.device,
                                       memSize,
                                       stream);
        }

        if(hiprt != hipSuccess)
            throw std::runtime_error("hipMemcpy failed");

        // all work is enqueued to the stream, record the event on
        // the stream
        if(hipEventRecord(event, stream) != hipSuccess)
            throw std::runtime_error("hipEventRecord failed");
    }
    else
    {
#if !defined ROCFFT_MPI_ENABLE
        throw std::runtime_error("MPI communication not enabled");
#else
        if(srcLocation.comm_rank == local_comm_rank)
        {
            MPI_Request request;
            const auto  mpiret = MPI_Isend(srcWithOffset,
                                          numElems,
                                          rocfft_type_to_mpi_type(precision, arrayType),
                                          destLocation.comm_rank,
                                          multiPlanIdx,
                                          plan->desc.mpi_comm,
                                          &request);
            if(mpiret != MPI_SUCCESS)
            {
                throw std::runtime_error("MPI_Isend PointToPoint failed on rank "
                                         + std::to_string(local_comm_rank));
            }
            comm_requests.push_back(request);
        }
        else if(destLocation.comm_rank == local_comm_rank)
        {
            MPI_Request request;
            const auto  mpiret = MPI_Irecv(destWithOffset,
                                          numElems,
                                          rocfft_type_to_mpi_type(precision, arrayType),
                                          srcLocation.comm_rank,
                                          multiPlanIdx,
                                          plan->desc.mpi_comm,
                                          &request);
            if(mpiret != MPI_SUCCESS)
            {
                throw std::runtime_error("MPI_Irecv PointToPoint failed on rank "
                                         + std::to_string(local_comm_rank));
            }
            comm_requests.push_back(request);
        }
#endif
    }
}

void CommPointToPoint::Wait()
{
    WaitCommRequests();

    if(event && hipEventSynchronize(event) != hipSuccess)
        throw std::runtime_error("hipEventSynchronize failed");
}

void CommPointToPoint::Print(rocfft_ostream& os, const int indent) const
{
    const std::string indentStr(indent * 4, ' ');

    os << indentStr << "CommPointToPoint " << precision_name(precision) << " "
       << PrintArrayType(arrayType) << ":"
       << "\n";
    os << indentStr << "  srcCommRank: " << srcLocation.comm_rank << "\n";
    os << indentStr << "  srcDeviceID: " << srcLocation.device << "\n";
    os << indentStr << "  srcBuf: " << PrintBufferPtrOffset(srcPtr, srcOffset) << "\n";
    os << indentStr << "  destCommRank: " << destLocation.comm_rank << "\n";
    os << indentStr << "  destDeviceID: " << destLocation.device << "\n";
    os << indentStr << "  destBuf: " << PrintBufferPtrOffset(destPtr, destOffset) << "\n";
    os << indentStr << "  numElems: " << numElems << "\n";
    os << std::endl;
}

#ifdef ROCFFT_RCCL_ENABLE
// RCCL AllToAll implementation
void CommRCCLAllToAll::ExecuteAsync(const rocfft_plan                     plan,
                                    void*                                 in_buffer[],
                                    void*                                 out_buffer[],
                                    const rocfft_execution_info_internal& info,
                                    size_t                                multiPlanIdx)
{
    const auto local_locs = rccl.get_local_locations();

    if(LOG_PLAN_ENABLED())
    {
        log_plan("CommRCCLAllToAll: count_per_rank=" + std::to_string(count_per_rank)
                 + ", nranks=" + std::to_string(rccl.num_ranks())
                 + ", nlocal=" + std::to_string(local_locs.size()) + ", "
                 + precision_name(precision) + " " + PrintArrayType(arrayType) + "\n");
    }

    std::vector<const void*> send_ptrs(agents.size(), nullptr);
    std::vector<void*>       recv_ptrs(agents.size(), nullptr);
    for(const auto& loc : local_locs)
    {
        const int            r = rccl.get_rank(loc);
        rocfft_scoped_device dev(loc.device);
        send_ptrs[r] = agents[r].sendBuffer.get(in_buffer, out_buffer, local_comm_rank, info);
        recv_ptrs[r] = agents[r].recvBuffer.get(in_buffer, out_buffer, local_comm_rank, info);
    }

    rccl.alltoall(send_ptrs, recv_ptrs, count_per_rank, precision, arrayType);

    for(const auto& loc : local_locs)
    {
        const int r = rccl.get_rank(loc);
        if(!agents[r].event)
            continue;
        rocfft_scoped_device dev(loc.device);
        if(hipEventRecord(agents[r].event, rccl.get_stream(loc.device)) != hipSuccess)
            throw std::runtime_error("hipEventRecord failed for RCCL AllToAll on device "
                                     + std::to_string(loc.device));
    }
}

void CommRCCLAllToAll::Wait()
{
    // poll each completion event until the collective finishes
    for(size_t r = 0; r < agents.size(); ++r)
    {
        if(!agents[r].event)
            continue;

        hipError_t status;
        while((status = hipEventQuery(agents[r].event)) == hipErrorNotReady)
            std::this_thread::yield();
        if(status != hipSuccess)
            throw std::runtime_error("hipEventQuery failed for RCCL AllToAll");
    }
}

void CommRCCLAllToAll::Print(rocfft_ostream& os, const int indent) const
{
    const std::string indentStr(indent * 4, ' ');
    const auto        locations = rccl.get_locations();

    os << indentStr << "CommRCCLAllToAll " << precision_name(precision) << " "
       << PrintArrayType(arrayType) << ":\n";
    os << indentStr << "  count_per_rank: " << count_per_rank << "\n";
    os << indentStr << "  num_ranks: " << agents.size() << "\n";
    for(size_t r = 0; r < agents.size(); ++r)
    {
        os << indentStr << "  rank " << r << ": " << locations[r].str()
           << " sendBuf=" << PrintBufferPtrOffset(agents[r].sendBuffer, 0)
           << " recvBuf=" << PrintBufferPtrOffset(agents[r].recvBuffer, 0) << "\n";
    }
    os << std::endl;
}

// RCCL grouped send/recv implementation
void CommRCCLGrouped::ExecuteAsync(const rocfft_plan                     plan,
                                   void*                                 in_buffer[],
                                   void*                                 out_buffer[],
                                   const rocfft_execution_info_internal& info,
                                   size_t                                multiPlanIdx)
{
    if(LOG_PLAN_ENABLED())
    {
        size_t nsends = 0, nrecvs = 0;
        for(const auto& t : transfers)
        {
            if(t.op == rccl_op::send)
                ++nsends;
            else
                ++nrecvs;
        }
        log_plan("CommRCCLGrouped: " + std::to_string(nsends) + " sends, " + std::to_string(nrecvs)
                 + " recvs, " + precision_name(precision) + " " + PrintArrayType(arrayType) + "\n");
    }

    if(transfers.empty())
        return;

    // batch all send/recv into one RCCL group; group.end() (ncclGroupEnd)
    // is what enqueues the work, so event recording must happen after it
    rocfft_rccl_group_t group;

    for(auto& t : transfers)
    {
        if(t.local_location.comm_rank == local_comm_rank)
        {
            rocfft_scoped_device dev(t.local_location.device);

            void* data_ptr = ptr_offset(t.buffer.get(in_buffer, out_buffer, local_comm_rank, info),
                                        t.offset,
                                        precision,
                                        arrayType);

            // endpoints are addressed by plan-communicator location; the wrapper
            // maps the peer to its NCCL rank
            switch(t.op)
            {
            case rccl_op::send:
                rccl.send(data_ptr,
                          t.count,
                          t.peer_location,
                          t.local_location.device,
                          precision,
                          arrayType);
                break;
            case rccl_op::recv:
                rccl.recv(data_ptr,
                          t.count,
                          t.peer_location,
                          t.local_location.device,
                          precision,
                          arrayType);
                break;
            }
        }
    }

    // close the group explicitly so a launch failure throws before events record
    group.end();

    // record a completion event per local transfer on the comm-owned
    // stream it was enqueued on, so Wait() can sync on events.
    for(auto& t : transfers)
    {
        if(t.event)
        {
            rocfft_scoped_device dev(t.local_location.device);
            if(hipEventRecord(t.event, rccl.get_stream(t.local_location.device)) != hipSuccess)
                throw std::runtime_error("hipEventRecord failed for RCCL Grouped on device "
                                         + std::to_string(t.local_location.device));
        }
    }
}

void CommRCCLGrouped::Wait()
{
    // poll each completion event until the transfer finishes
    for(auto& t : transfers)
    {
        if(!t.event)
            continue;

        hipError_t status;
        while((status = hipEventQuery(t.event)) == hipErrorNotReady)
            std::this_thread::yield();
        if(status != hipSuccess)
            throw std::runtime_error("hipEventQuery failed for RCCL Grouped");
    }
}

void CommRCCLGrouped::Print(rocfft_ostream& os, const int indent) const
{
    const std::string indentStr(indent * 4, ' ');

    os << indentStr << "CommRCCLGrouped " << precision_name(precision) << " "
       << PrintArrayType(arrayType) << ":\n";
    os << indentStr << "  num_transfers: " << transfers.size() << "\n";
    for(size_t i = 0; i < transfers.size(); ++i)
    {
        const auto& t       = transfers[i];
        const bool  is_send = (t.op == rccl_op::send);
        os << indentStr << "  " << (is_send ? "Send" : "Recv") << " " << t.count << " elems "
           << (is_send ? "to" : "from") << " (comm_rank=" << t.peer_location.comm_rank
           << ", device=" << t.peer_location.device << ")"
           << " on device " << t.local_location.device << "\n";
    }
    os << std::endl;
}
#endif // ROCFFT_RCCL_ENABLE

void CommScatter::ExecuteAsync(const rocfft_plan                     plan,
                               void*                                 in_buffer[],
                               void*                                 out_buffer[],
                               const rocfft_execution_info_internal& info,
                               size_t                                multiPlanIdx)
{
    rocfft_scoped_device dev(srcLocation.device);

    if(LOG_PLAN_ENABLED())
    {
        log_plan("CommScatter\n");
    }

    for(unsigned int opIdx = 0; opIdx < ops.size(); ++opIdx)
    {
        const auto& op = ops[opIdx];

        auto srcWithOffset = ptr_offset(srcPtr.get(in_buffer, out_buffer, local_comm_rank, info),
                                        op.srcOffset,
                                        precision,
                                        arrayType);
        auto destWithOffset
            = ptr_offset(op.destPtr.get(in_buffer, out_buffer, local_comm_rank, info),
                         op.destOffset,
                         precision,
                         arrayType);

        hipError_t err = hipSuccess;
        if(op.destLocation.comm_rank == srcLocation.comm_rank)
        {
            const auto memSize = op.numElems * element_size(precision, arrayType);
            if(local_comm_rank == op.destLocation.comm_rank)
            {
                if(srcLocation.device == op.destLocation.device)
                    err = hipMemcpyAsync(
                        destWithOffset, srcWithOffset, memSize, hipMemcpyDeviceToDevice, stream);
                else
                    err = hipMemcpyPeerAsync(destWithOffset,
                                             op.destLocation.device,
                                             srcWithOffset,
                                             srcLocation.device,
                                             memSize,
                                             stream);

                if(err != hipSuccess)
                    throw std::runtime_error("hipMemcpy failed");
            }
        }
        else
        {
            // Inter-process communication
#if !defined ROCFFT_MPI_ENABLE
            throw std::runtime_error("MPI communication not enabled");
#else
            if(local_comm_rank == srcLocation.comm_rank)
            {
                MPI_Request request;
                const auto  mpiret = MPI_Isend(srcWithOffset,
                                              op.numElems,
                                              rocfft_type_to_mpi_type(precision, arrayType),
                                              op.destLocation.comm_rank,
                                              GetOperationCommTag(multiPlanIdx, opIdx),
                                              plan->desc.mpi_comm,
                                              &request);
                if(mpiret != MPI_SUCCESS)
                {
                    throw std::runtime_error("MPI_Isend failed on rank"
                                             + std::to_string(local_comm_rank));
                }
                comm_requests.push_back(request);
            }
            else if(local_comm_rank == op.destLocation.comm_rank)
            {
                MPI_Request request;
                const auto  mpiret = MPI_Irecv(destWithOffset,
                                              op.numElems,
                                              rocfft_type_to_mpi_type(precision, arrayType),
                                              srcLocation.comm_rank,
                                              GetOperationCommTag(multiPlanIdx, opIdx),
                                              plan->desc.mpi_comm,
                                              &request);
                if(mpiret != MPI_SUCCESS)
                {
                    throw std::runtime_error("MPI_Irecv failed on rank"
                                             + std::to_string(local_comm_rank) + " for op index "
                                             + std::to_string(opIdx));
                }
                comm_requests.push_back(request);
            }

#endif
        }
    }
    // All rank-local work is enqueued to the stream, record the
    // event on the stream
    if(event && hipEventRecord(event, stream) != hipSuccess)
        throw std::runtime_error("hipEventRecord failed");
}

void CommScatter::Wait()
{
    WaitCommRequests();

    if(event && hipEventSynchronize(event) != hipSuccess)
        throw std::runtime_error("hipEventSynchronize failed");
}

void CommScatter::Print(rocfft_ostream& os, const int indent) const
{
    std::string indentStr;
    int         i = indent;
    while(i--)
        indentStr += "    ";

    os << indentStr << "CommScatter " << precision_name(precision) << " "
       << PrintArrayType(arrayType) << ":\n";
    os << indentStr << "  srcCommRank: " << srcLocation.comm_rank << "\n";
    os << indentStr << "  srcDeviceID: " << srcLocation.device << "\n";

    for(const auto& op : ops)
    {
        os << indentStr << "    destCommRank: " << op.destLocation.comm_rank << "\n";
        os << indentStr << "    destDeviceID: " << op.destLocation.device << "\n";
        os << indentStr << "    srcBuf: " << PrintBufferPtrOffset(srcPtr, op.srcOffset) << "\n";
        os << indentStr << "    destBuf: " << PrintBufferPtrOffset(op.destPtr, op.destOffset)
           << "\n";
        os << indentStr << "    numElems: " << op.numElems << "\n";
        os << "\n";
    }
}

void CommGather::ExecuteAsync(const rocfft_plan                     plan,
                              void*                                 in_buffer[],
                              void*                                 out_buffer[],
                              const rocfft_execution_info_internal& info,
                              size_t                                multiPlanIdx)
{
    if(LOG_PLAN_ENABLED())
    {
        log_plan("CommGather\n");
    }

    for(unsigned int opIdx = 0; opIdx < ops.size(); ++opIdx)
    {
        const auto& op     = ops[opIdx];
        auto&       stream = streams[opIdx];
        auto&       event  = events[opIdx];

        rocfft_scoped_device dev(op.srcLocation.device);

        auto srcWithOffset = ptr_offset(op.srcPtr.get(in_buffer, out_buffer, local_comm_rank, info),
                                        op.srcOffset,
                                        precision,
                                        arrayType);
        auto destWithOffset = ptr_offset(destPtr.get(in_buffer, out_buffer, local_comm_rank, info),
                                         op.destOffset,
                                         precision,
                                         arrayType);

        hipError_t err = hipSuccess;
        if(destLocation.comm_rank == op.srcLocation.comm_rank)
        {
            const auto memSize = op.numElems * element_size(precision, arrayType);

            if(local_comm_rank == destLocation.comm_rank)
            {
                if(op.srcLocation.device == destLocation.device)
                {
                    err = hipMemcpyAsync(
                        destWithOffset, srcWithOffset, memSize, hipMemcpyDeviceToDevice, stream);
                }
                else
                {
                    err = hipMemcpyPeerAsync(destWithOffset,
                                             destLocation.device,
                                             srcWithOffset,
                                             op.srcLocation.device,
                                             memSize,
                                             stream);
                }
                if(err != hipSuccess)
                    throw std::runtime_error("hipMemcpy failed");
            }
        }
        else
        {
            // Inter-process communication
#if !defined ROCFFT_MPI_ENABLE
            throw std::runtime_error("MPI communication not enabled");
#else

            if(local_comm_rank == op.srcLocation.comm_rank)
            {
                MPI_Request request;
                auto        rcmpi = MPI_Isend(srcWithOffset,
                                       op.numElems,
                                       rocfft_type_to_mpi_type(precision, arrayType),
                                       destLocation.comm_rank,
                                       GetOperationCommTag(multiPlanIdx, opIdx),
                                       plan->desc.mpi_comm,
                                       &request);
                if(rcmpi != MPI_SUCCESS)
                    throw std::runtime_error("MPI_Isend failed: " + std::to_string(rcmpi));
                comm_requests.push_back(request);
            }
            else if(local_comm_rank == destLocation.comm_rank)
            {
                MPI_Request request;
                auto        rcmpi = MPI_Irecv(destWithOffset,
                                       op.numElems,
                                       rocfft_type_to_mpi_type(precision, arrayType),
                                       op.srcLocation.comm_rank,
                                       GetOperationCommTag(multiPlanIdx, opIdx),
                                       plan->desc.mpi_comm,
                                       &request);
                if(rcmpi != MPI_SUCCESS)
                    throw std::runtime_error("MPI_Irecv failed: " + std::to_string(rcmpi));
                comm_requests.push_back(request);
            }
#endif
        }

        // All work for this stream is enqueued, record the event on
        // the stream.  The event is only allocated if necessary, so
        // check it before recording.
        if(event && hipEventRecord(event, stream) != hipSuccess)
            throw std::runtime_error("hipEventRecord failed");
    }
}

void CommGather::Wait()
{
    WaitCommRequests();

    for(const auto& event : events)
    {
        if(event && hipEventSynchronize(event) != hipSuccess)
            throw std::runtime_error("hipEventSynchronize failed");
    }
}

void CommGather::Print(rocfft_ostream& os, const int indent) const
{
    std::string indentStr;
    int         i = indent;
    while(i--)
        indentStr += "    ";

    os << indentStr << "CommGather " << precision_name(precision) << " "
       << PrintArrayType(arrayType) << ":"
       << "\n";
    os << indentStr << "  destCommRank: " << destLocation.comm_rank << "\n";
    os << indentStr << "  destDeviceID: " << destLocation.device << "\n";

    for(const auto& op : ops)
    {
        os << indentStr << "    srcCommRank: " << op.srcLocation.comm_rank << "\n";
        os << indentStr << "    srcDeviceID: " << op.srcLocation.device << "\n";
        os << indentStr << "    srcBuf: " << PrintBufferPtrOffset(op.srcPtr, op.srcOffset) << "\n";
        os << indentStr << "    destBuf: " << PrintBufferPtrOffset(destPtr, op.destOffset) << "\n";
        os << indentStr << "    numElems: " << op.numElems << "\n";
        os << "\n";
    }
}

void CommAllToAll::ExecuteAsync(const rocfft_plan                     plan,
                                void*                                 in_buffer[],
                                void*                                 out_buffer[],
                                const rocfft_execution_info_internal& info,
                                size_t                                multiPlanIdx)
{
    if(LOG_PLAN_ENABLED())
    {
        log_plan("CommAllToAll: deciding between MPI_Ialltoall and MPI_Ialltoallv\n");
    }

#ifdef ROCFFT_MPI_ENABLE
    auto mpi_comm = ActiveMPIComm(plan);

    MPI_Request  request;
    MPI_Datatype elem_type       = rocfft_type_to_mpi_type(precision, arrayType);
    const int    local_comm_rank = plan->desc.get_local_comm_rank();

    if(uniform_counts)
    {
        if(LOG_PLAN_ENABLED())
            log_plan("Using MPI_Ialltoall\n");

        size_t send_count_elems = sendCounts[0];
        if(send_count_elems > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            comm_status   = COMM_MPI_ERROR;
            error_message = "send count too large to fit in MPI int on rank "
                            + std::to_string(local_comm_rank);
            return;
        }

        const int send_count = static_cast<int>(send_count_elems);

        const auto mpiret = MPI_Ialltoall(sendBuf.get(in_buffer, out_buffer, local_comm_rank, info),
                                          send_count,
                                          elem_type,
                                          recvBuf.get(in_buffer, out_buffer, local_comm_rank, info),
                                          send_count,
                                          elem_type,
                                          mpi_comm,
                                          &request);

        if(mpiret != MPI_SUCCESS)
        {
            char errmsg[MPI_MAX_ERROR_STRING];
            int  errlen = 0;
            MPI_Error_string(mpiret, errmsg, &errlen);

            comm_status   = COMM_MPI_ERROR;
            error_message = "MPI_Ialltoall failed on rank " + std::to_string(local_comm_rank) + ": "
                            + std::string(errmsg);

            return;
        }
    }
    else
    {
        if(LOG_PLAN_ENABLED())
            log_plan("Using MPI_Ialltoallv\n");

        // non-uniform exchange case (default)

        // MPI takes ints for everything, safely convert our size_t elements to int bytes
        // prevent overflow for large batched transforms
        auto convertToInt = [&](const std::vector<size_t>& src, std::vector<int>& dest) -> bool {
            dest.clear();
            dest.reserve(src.size());
            for(size_t v : src)
            {
                if(v > static_cast<size_t>(std::numeric_limits<int>::max()))
                    return false; // overflow
                dest.push_back(static_cast<int>(v));
            }
            return true;
        };

        std::vector<int> intSendOffsets;
        std::vector<int> intSendCounts;
        std::vector<int> intRecvOffsets;
        std::vector<int> intRecvCounts;

        if(!convertToInt(sendOffsets, intSendOffsets) || !convertToInt(sendCounts, intSendCounts)
           || !convertToInt(recvOffsets, intRecvOffsets)
           || !convertToInt(recvCounts, intRecvCounts))
        {
            comm_status   = COMM_MPI_ERROR;
            error_message = "send/recv counts or offsets too large to fit in MPI int on rank "
                            + std::to_string(local_comm_rank);
            return;
        }

        const auto mpiret
            = MPI_Ialltoallv(sendBuf.get(in_buffer, out_buffer, local_comm_rank, info),
                             intSendCounts.data(),
                             intSendOffsets.data(),
                             elem_type,
                             recvBuf.get(in_buffer, out_buffer, local_comm_rank, info),
                             intRecvCounts.data(),
                             intRecvOffsets.data(),
                             elem_type,
                             mpi_comm,
                             &request);

        if(mpiret != MPI_SUCCESS)
        {
            char errmsg[MPI_MAX_ERROR_STRING];
            int  errlen = 0;
            MPI_Error_string(mpiret, errmsg, &errlen);

            comm_status   = COMM_MPI_ERROR;
            error_message = "MPI_Ialltoallv failed on rank " + std::to_string(local_comm_rank)
                            + ": " + std::string(errmsg);

            return;
        }
    }

    comm_requests.push_back(request);

#else
    throw std::runtime_error("CommAllToAll not implemented");
#endif
}

void CommAllToAll::Wait()
{
    WaitCommRequests();

    if(comm_status == COMM_MPI_ERROR)
    {
        // Now it's safe to throw or return error
        throw std::runtime_error(error_message);
    }
}

void CommAllToAll::Print(rocfft_ostream& os, const int indent) const
{
    std::string indentStr;
    int         i = indent;
    while(i--)
        indentStr += "    ";

    auto printVec = [&os](const char* prefix, const std::vector<size_t>& vec) {
        os << prefix << ": ";
        for(auto val : vec)
            os << val << " ";
        os << "\n";
    };

    os << indentStr << "CommAllToAll " << precision_name(precision) << " "
       << PrintArrayType(arrayType) << (uniform_counts ? " (MPI_Ialltoall)" : " (MPI_Ialltoallv)")
       << ":\n";

    if(uniform_counts)
    {
        // alltoall: just print the count once
        os << indentStr << " count_per_rank: " << sendCounts[0] << "\n";
    }
    else
    {
        // alltoallv: print full arrays
        printVec("sendOffsets", sendOffsets);
        printVec("sendCounts", sendCounts);
        printVec("recvOffsets", recvOffsets);
        printVec("recvCounts", recvCounts);
    }
}

void ExecPlan::Print(rocfft_ostream& os, const int indent) const
{
    std::string indentStr;
    int         i = indent;
    while(i--)
        indentStr += "    ";
    os << indentStr << "MPI rank: " << local_comm_rank << "\n";
    os << indentStr << "ExecPlan:" << std::endl;
    os << indentStr << "  deviceID: " << location.device << std::endl;
    os << indentStr << "  local_comm_rank:" << local_comm_rank << "\n";
    os << indentStr << "  commRanks:" << location.comm_rank << std::endl;
    if(inputPtr)
        os << indentStr << "  inputPtr: " << inputPtr.str() << std::endl;
    if(outputPtr)
        os << indentStr << "  outputPtr: " << outputPtr.str() << std::endl;
    if(workPtr)
        os << indentStr << "  workPtr: " << workPtr.str() << std::endl;

    PrintNode(os, *this, indent);
}
