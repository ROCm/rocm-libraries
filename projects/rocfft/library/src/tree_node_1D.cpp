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

#include "tree_node_1D.h"
#include "../../shared/arithmetic.h"
#include "../../shared/precision_type.h"
#include "function_pool.h"
#include "fuse_shim.h"
#include "node_factory.h"
#include "repo.h"
#include "tuning_helper.h"
#include <numeric>

void Transpose1DNode::BuildTree_internal(SchemeTreeVec&)
{
    if(inStride[0] != 1)
    {
        auto transpose    = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE, this);
        transpose->length = length;
        std::swap(transpose->length[0], transpose->length[1]);
        transpose->dimension = 2;
        transpose->SetTransposeOutputLength();
        if(outStride[0] != 1)
            transpose->allowedOutBuf = OB_TEMP;
        childNodes.emplace_back(std::move(transpose));
    }

    NodeMetaData rowData(this);
    rowData.length = length;
    auto row       = NodeFactory::CreateExplicitNode(rowData, this);
    if(outStride[0] != 1)
        row->allowedOutBuf = OB_TEMP;
    row->RecursiveBuildTree();
    childNodes.emplace_back(std::move(row));

    if(outStride[0] != 1)
    {
        auto transpose       = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE, this);
        transpose->length    = length;
        transpose->dimension = 2;
        // Buffer assignment needs this footprint before AssignParams runs.
        transpose->outStride = outStride;
        transpose->SetTransposeOutputLength();
        childNodes.emplace_back(std::move(transpose));
    }
}

void Transpose1DNode::AssignParams_internal()
{
    const bool transposeIn  = inStride[0] != 1;
    const bool transposeOut = outStride[0] != 1;
    const bool scratchInput = transposeIn && childNodes.front()->obOut == OB_TEMP;
    auto&      row          = childNodes[transposeIn ? 1 : 0];

    // Packed rows in scratch, or the user's row layout if the first transpose
    // can write to the output buffer and the FFT can run there in place.
    std::vector<size_t> packedStride;
    size_t              packedDist = 1;
    if(scratchInput || transposeOut)
    {
        packedStride.reserve(length.size());
        for(auto len : length)
        {
            packedStride.push_back(packedDist);
            packedDist *= len;
        }
    }

    row->inStride = transposeIn ? (scratchInput ? packedStride : outStride) : inStride;
    row->iDist    = transposeIn ? (scratchInput ? packedDist : oDist) : iDist;
    if(transposeIn)
    {
        auto& transpose      = childNodes.front();
        transpose->inStride  = inStride;
        transpose->outStride = row->inStride;
        transpose->iDist     = iDist;
        transpose->oDist     = row->iDist;
        std::swap(transpose->inStride[0], transpose->inStride[1]);
        std::swap(transpose->outStride[0], transpose->outStride[1]);
    }

    row->outStride = transposeOut ? packedStride : outStride;
    row->oDist     = transposeOut ? packedDist : oDist;
    row->AssignParams();

    if(transposeOut)
    {
        auto& transpose      = childNodes.back();
        transpose->inStride  = row->outStride;
        transpose->outStride = outStride;
        transpose->iDist     = row->oDist;
        transpose->oDist     = oDist;
    }
}

/*****************************************************
 * L1D_TRTRT  *
 *****************************************************/
void TRTRT1DNode::BuildTree_internal(SchemeTreeVec& child_scheme_trees)
{
    bool noSolution = child_scheme_trees.empty();

    // check schemes from solution map
    ComputeScheme determined_scheme_node1 = CS_NONE;
    if(!noSolution)
    {
        if((child_scheme_trees.size() != 5)
           || (child_scheme_trees[0]->curScheme != CS_KERNEL_TRANSPOSE)
           || (child_scheme_trees[2]->curScheme != CS_KERNEL_TRANSPOSE)
           || (child_scheme_trees[3]->curScheme != CS_KERNEL_STOCKHAM)
           || (child_scheme_trees[4]->curScheme != CS_KERNEL_TRANSPOSE))
        {
            throw std::runtime_error("TRTRT1DNode: Unexpected child scheme from solution map");
        }
        determined_scheme_node1 = child_scheme_trees[1]->curScheme;
    }

    size_t lenFactor1 = length.back();
    size_t lenFactor0 = length[0] / lenFactor1;
    if(lenFactor0 * lenFactor1 != length[0])
        throw std::runtime_error("L1D_TRTRT wrong factorization");
    length.pop_back();

    // first transpose
    auto trans1Plan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE, this);
    trans1Plan->length.push_back(lenFactor0);
    trans1Plan->length.push_back(lenFactor1);
    trans1Plan->dimension = 2;
    for(size_t index = 1; index < length.size(); index++)
    {
        trans1Plan->length.push_back(length[index]);
    }
    trans1Plan->SetTransposeOutputLength();

    // first row fft
    NodeMetaData row1PlanData(this);
    row1PlanData.length.push_back(lenFactor1);
    row1PlanData.length.push_back(lenFactor0);
    row1PlanData.dimension = 1;
    for(size_t index = 1; index < length.size(); index++)
    {
        row1PlanData.length.push_back(length[index]);
    }

    auto row1Plan = NodeFactory::CreateExplicitNode(row1PlanData, this, determined_scheme_node1);
    row1Plan->large1D = 0;
    row1Plan->RecursiveBuildTree((noSolution) ? nullptr : child_scheme_trees[1].get());

    // second transpose
    auto trans2Plan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE, this);
    trans2Plan->length.push_back(lenFactor1);
    trans2Plan->length.push_back(lenFactor0);
    trans2Plan->dimension = 2;
    trans2Plan->large1D   = length[0];
    for(size_t index = 1; index < length.size(); index++)
    {
        trans2Plan->length.push_back(length[index]);
    }
    trans2Plan->SetTransposeOutputLength();

    // second row fft
    auto row2Plan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_STOCKHAM, this);
    row2Plan->length.push_back(lenFactor0);
    row2Plan->length.push_back(lenFactor1);
    row2Plan->dimension = 1;
    for(size_t index = 1; index < length.size(); index++)
    {
        row2Plan->length.push_back(length[index]);
    }

    // third transpose
    auto trans3Plan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE, this);
    trans3Plan->length.push_back(lenFactor0);
    trans3Plan->length.push_back(lenFactor1);
    trans3Plan->dimension = 2;
    for(size_t index = 1; index < length.size(); index++)
    {
        trans3Plan->length.push_back(length[index]);
    }
    trans3Plan->SetTransposeOutputLength();

    // --------------------------------
    // Fuse Shims
    // --------------------------------
    auto TR
        = NodeFactory::CreateFuseShim(FT_TRANS_WITH_STOCKHAM, {trans1Plan.get(), row1Plan.get()});
    if(TR->IsSchemeFusable())
        fuseShims.emplace_back(std::move(TR));

    auto RT
        = NodeFactory::CreateFuseShim(FT_STOCKHAM_WITH_TRANS, {row2Plan.get(), trans3Plan.get()});
    if(RT->IsSchemeFusable())
        fuseShims.emplace_back(std::move(RT));

    // --------------------------------
    // Push to child nodes : TRTRT
    // --------------------------------
    childNodes.emplace_back(std::move(trans1Plan));
    childNodes.emplace_back(std::move(row1Plan));
    childNodes.emplace_back(std::move(trans2Plan));
    childNodes.emplace_back(std::move(row2Plan));
    childNodes.emplace_back(std::move(trans3Plan));
}

void TRTRT1DNode::AssignParams_internal()
{
    auto& trans1Plan = childNodes[0];
    auto& row1Plan   = childNodes[1];
    auto& trans2Plan = childNodes[2];
    auto& row2Plan   = childNodes[3];
    auto& trans3Plan = childNodes[4];

    trans1Plan->inStride.push_back(inStride[0]);
    trans1Plan->inStride.push_back(trans1Plan->length[0] * inStride[0]);
    trans1Plan->iDist = iDist;
    for(size_t index = 1; index < length.size(); index++)
        trans1Plan->inStride.push_back(inStride[index]);

    if(trans1Plan->obOut == OB_TEMP)
    {
        trans1Plan->outStride.push_back(trans1Plan->length[1]);
        trans1Plan->outStride.push_back(1);
        trans1Plan->oDist = trans1Plan->length[0] * trans1Plan->outStride[0];

        for(size_t index = 1; index < length.size(); index++)
        {
            trans1Plan->outStride.push_back(trans1Plan->oDist);
            trans1Plan->oDist *= length[index];
        }
    }
    else
    {
        if((parent == NULL) || (parent->scheme == CS_L1D_TRTRT))
        {
            trans1Plan->outStride.push_back(outStride[0] * (trans1Plan->length[1]));
            trans1Plan->outStride.push_back(outStride[0]);
            trans1Plan->oDist = oDist;

            for(size_t index = 1; index < length.size(); index++)
                trans1Plan->outStride.push_back(outStride[index]);
        }
        else
        {
            // we dont have B info here, need to assume packed data and descended
            // from 2D/3D
            // assert((parent->obOut == OB_USER_OUT) || (parent->obOut == OB_TEMP_CMPLX_FOR_REAL));

            trans1Plan->outStride.push_back(trans1Plan->length[1]);
            trans1Plan->outStride.push_back(1);
            trans1Plan->oDist = trans1Plan->length[0] * trans1Plan->length[1];

            for(size_t index = 1; index < length.size(); index++)
            {
                trans1Plan->outStride.push_back(trans1Plan->oDist);
                trans1Plan->oDist *= length[index];
            }
        }
    }

    row1Plan->inStride = trans1Plan->outStride;
    std::swap(row1Plan->inStride[0], row1Plan->inStride[1]);
    row1Plan->iDist = trans1Plan->oDist;

    if(row1Plan->placement == rocfft_placement_inplace)
    {
        row1Plan->outStride = row1Plan->inStride;
        row1Plan->oDist     = row1Plan->iDist;
    }
    else
    {
        row1Plan->outStride.push_back(outStride[0]);
        row1Plan->outStride.push_back(outStride[0] * row1Plan->length[0]);
        row1Plan->oDist = oDist;

        for(size_t index = 1; index < length.size(); index++)
            row1Plan->outStride.push_back(outStride[index]);
    }

    row1Plan->AssignParams();

    trans2Plan->inStride = row1Plan->outStride;
    trans2Plan->iDist    = row1Plan->oDist;

    if(trans2Plan->obOut == OB_TEMP)
    {
        trans2Plan->outStride.push_back(trans2Plan->length[1]);
        trans2Plan->outStride.push_back(1);
        trans2Plan->oDist = trans2Plan->length[0] * trans2Plan->outStride[0];

        for(size_t index = 1; index < length.size(); index++)
        {
            trans2Plan->outStride.push_back(trans2Plan->oDist);
            trans2Plan->oDist *= length[index];
        }
    }
    else
    {
        if((parent == NULL) || (parent && (parent->scheme == CS_L1D_TRTRT)))
        {
            trans2Plan->outStride.push_back(outStride[0] * (trans2Plan->length[1]));
            trans2Plan->outStride.push_back(outStride[0]);
            trans2Plan->oDist = oDist;

            for(size_t index = 1; index < length.size(); index++)
                trans2Plan->outStride.push_back(outStride[index]);
        }
        else
        {
            // we dont have B info here, need to assume packed data and descended
            // from 2D/3D
            trans2Plan->outStride.push_back(trans2Plan->length[1]);
            trans2Plan->outStride.push_back(1);
            trans2Plan->oDist = trans2Plan->length[0] * trans2Plan->length[1];

            for(size_t index = 1; index < length.size(); index++)
            {
                trans2Plan->outStride.push_back(trans2Plan->oDist);
                trans2Plan->oDist *= length[index];
            }
        }
    }

    row2Plan->inStride = trans2Plan->outStride;
    std::swap(row2Plan->inStride[0], row2Plan->inStride[1]);
    row2Plan->iDist = trans2Plan->oDist;

    if(row2Plan->obIn == row2Plan->obOut)
    {
        row2Plan->outStride = row2Plan->inStride;
        row2Plan->oDist     = row2Plan->iDist;
    }
    else if(row2Plan->obOut == OB_TEMP)
    {
        row2Plan->outStride.push_back(1);
        row2Plan->outStride.push_back(row2Plan->length[0]);
        row2Plan->oDist = row2Plan->length[1] * row2Plan->outStride[1];

        for(size_t index = 1; index < length.size(); index++)
        {
            row2Plan->outStride.push_back(row2Plan->oDist);
            row2Plan->oDist *= length[index];
        }
    }
    else
    {
        if((parent == NULL) || (parent && (parent->scheme == CS_L1D_TRTRT)))
        {
            row2Plan->outStride.push_back(outStride[0]);
            row2Plan->outStride.push_back(outStride[0] * (row2Plan->length[0]));
            row2Plan->oDist = oDist;

            for(size_t index = 1; index < length.size(); index++)
                row2Plan->outStride.push_back(outStride[index]);
        }
        else
        {
            // we dont have B info here, need to assume packed data and descended
            // from 2D/3D
            row2Plan->outStride.push_back(1);
            row2Plan->outStride.push_back(row2Plan->length[0]);
            row2Plan->oDist = row2Plan->length[0] * row2Plan->length[1];

            for(size_t index = 1; index < length.size(); index++)
            {
                row2Plan->outStride.push_back(row2Plan->oDist);
                row2Plan->oDist *= length[index];
            }
        }
    }

    trans3Plan->inStride = row2Plan->outStride;
    trans3Plan->iDist    = row2Plan->oDist;

    trans3Plan->outStride.push_back(outStride[0] * (trans3Plan->length[1]));
    trans3Plan->outStride.push_back(outStride[0]);
    trans3Plan->oDist = oDist;

    for(size_t index = 1; index < length.size(); index++)
        trans3Plan->outStride.push_back(outStride[index]);
}

/*****************************************************
 * L1D_CC  *
 *****************************************************/
void CC1DNode::BuildTree_internal(SchemeTreeVec& child_scheme_trees)
{
    bool noSolution = child_scheme_trees.empty();

    // check schemes from solution map
    if(!noSolution)
    {
        if((child_scheme_trees.size() != 2)
           || (child_scheme_trees[0]->curScheme != CS_KERNEL_STOCKHAM_BLOCK_CC)
           || (child_scheme_trees[1]->curScheme != CS_KERNEL_STOCKHAM_BLOCK_RC))
        {
            throw std::runtime_error("CC1DNode: Unexpected child scheme from solution map");
        }
    }

    size_t lenFactor1 = length.back();
    size_t lenFactor0 = length[0] / lenFactor1;
    if(lenFactor0 * lenFactor1 != length[0])
        throw std::runtime_error("L1D_CC wrong factorization");
    length.pop_back();

    // first plan, column-to-column
    auto col2colPlan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_STOCKHAM_BLOCK_CC, this);

    if(GetBluesteinFuseType() != BFT_NONE)
        col2colPlan->blue = blue;

    // large1D flag to confirm we need multiply twiddle factor
    col2colPlan->large1D = length[0];
    col2colPlan->length.push_back(lenFactor1);
    col2colPlan->length.push_back(lenFactor0);
    col2colPlan->dimension = 1;
    for(size_t index = 1; index < length.size(); index++)
    {
        col2colPlan->length.push_back(length[index]);
    }
    col2colPlan->outputLength = col2colPlan->length;
    std::swap(col2colPlan->outputLength[0], col2colPlan->outputLength[1]);

    // second plan, row-to-column
    auto row2colPlan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_STOCKHAM_BLOCK_RC, this);

    if(GetBluesteinFuseType() != BFT_NONE)
        row2colPlan->blue = blue;

    row2colPlan->length.push_back(lenFactor0);
    row2colPlan->length.push_back(lenFactor1);
    row2colPlan->dimension = 1;
    for(size_t index = 1; index < length.size(); index++)
    {
        row2colPlan->length.push_back(length[index]);
    }
    row2colPlan->outputLength = row2colPlan->length;
    std::swap(row2colPlan->outputLength[0], row2colPlan->outputLength[1]);

    // CC , RC
    childNodes.emplace_back(std::move(col2colPlan));
    childNodes.emplace_back(std::move(row2colPlan));
}

void CC1DNode::AssignParams_internal()
{
    auto& col2colPlan = childNodes[0];
    auto& row2colPlan = childNodes[1];

    if((obOut == OB_USER_OUT) || (obOut == OB_TEMP_CMPLX_FOR_REAL) || (obOut == OB_TEMP_BLUESTEIN))
    {
        // B -> T
        col2colPlan->inStride.push_back(inStride[0] * col2colPlan->length[1]);
        col2colPlan->inStride.push_back(inStride[0]);
        col2colPlan->iDist = iDist;

        col2colPlan->outStride.push_back(col2colPlan->length[1]);
        col2colPlan->outStride.push_back(1);
        col2colPlan->oDist = length[0];

        for(size_t index = 1; index < length.size(); index++)
        {
            col2colPlan->inStride.push_back(inStride[index]);
            col2colPlan->outStride.push_back(col2colPlan->oDist);
            col2colPlan->oDist *= length[index];
        }

        if(col2colPlan->GetBluesteinFuseType() == BFT_FWD_CHIRP_MUL
           || col2colPlan->GetBluesteinFuseType() == BFT_INV_CHIRP_MUL)
        {
            // identical convolution buffer layout on either I/O side
            std::vector<size_t> col2col_strides(col2colPlan->length.size(), 1);
            col2col_strides[0] = col2colPlan->length[1];
            auto tmp           = col2colPlan->length[0] * col2colPlan->length[1];
            for(size_t i = 2; i < col2col_strides.size(); i++)
            {
                col2col_strides[i] = tmp;
                tmp *= col2colPlan->length[i];
            }
            auto c2c_layout = data_set_t::full_range(
                col2colPlan->length, col2col_strides, col2colPlan->batch, tmp);
            c2c_layout.set_array_type(rocfft_array_type_complex_interleaved);
            c2c_layout.set_precision(precision);
            for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
                col2colPlan->blue->set_conv_buffer_layout(io, c2c_layout);
        }

        // T -> B
        row2colPlan->inStride.push_back(1);
        row2colPlan->inStride.push_back(row2colPlan->length[0]);
        row2colPlan->iDist = length[0];

        row2colPlan->outStride.push_back(outStride[0]);
        row2colPlan->outStride.push_back(outStride[0] * row2colPlan->length[1]);
        row2colPlan->oDist = oDist;

        for(size_t index = 1; index < length.size(); index++)
        {
            row2colPlan->inStride.push_back(row2colPlan->iDist);
            row2colPlan->iDist *= length[index];
            row2colPlan->outStride.push_back(outStride[index]);
        }

        if(row2colPlan->GetBluesteinFuseType() == BFT_FWD_CHIRP_MUL
           || row2colPlan->GetBluesteinFuseType() == BFT_INV_CHIRP_MUL)
        {
            for(auto io : {io_data_label::INPUT, io_data_label::OUTPUT})
            {
                const auto& lens
                    = io == io_data_label::INPUT ? row2colPlan->length : row2colPlan->outputLength;
                std::vector<size_t> row2col_strides(lens.size(), 1);
                row2col_strides[1] = lens[0];
                auto tmp           = lens[0] * lens[1];
                for(size_t i = 2; i < row2col_strides.size(); i++)
                {
                    row2col_strides[i] = tmp;
                    tmp *= lens[i];
                }
                auto r2c_layout
                    = data_set_t::full_range(lens, row2col_strides, row2colPlan->batch, tmp);
                r2c_layout.set_array_type(rocfft_array_type_complex_interleaved);
                r2c_layout.set_precision(precision);
                row2colPlan->blue->set_conv_buffer_layout(io, std::move(r2c_layout));
            }
        }
    }
    else
    {
        // a root node must output to OB_USER_OUT,
        // so if we're here, the parent must not be nullptr (not a root node)
        if(isRootNode())
            throw std::runtime_error("error: out-buffer mangled for root node (L1D_CC)");

        // Bluestein nodes only get here in AssignChirpBuffers' pre-pass, before buffers are assigned
        assert((obOut == OB_UNINIT || !blue)
               && "fused Bluestein stages must take the first branch once buffers are assigned");

        // here we don't have B info right away, we get it through its parent
        // T-> B
        col2colPlan->inStride.push_back(inStride[0] * col2colPlan->length[1]);
        col2colPlan->inStride.push_back(inStride[0]);
        col2colPlan->iDist = iDist;

        for(size_t index = 1; index < length.size(); index++)
        {
            col2colPlan->inStride.push_back(inStride[index]);
        }

        if(parent->scheme == CS_L1D_TRTRT)
        {
            col2colPlan->outStride.push_back(parent->outStride[0] * col2colPlan->length[1]);
            col2colPlan->outStride.push_back(parent->outStride[0]);
            col2colPlan->outStride.push_back(parent->outStride[0] * col2colPlan->length[1]
                                             * col2colPlan->length[0]);
            col2colPlan->oDist = parent->oDist;

            for(size_t index = 1; index < parent->length.size(); index++)
            {
                col2colPlan->outStride.push_back(parent->outStride[index]);
            }
        }
        else
        {
            // we dont have B info here, need to assume packed data and descended
            // from 2D/3D
            //assert(parent->outStride[0] == 1);

            col2colPlan->outStride.push_back(col2colPlan->length[1]);
            col2colPlan->outStride.push_back(1);
            col2colPlan->oDist = col2colPlan->length[1] * col2colPlan->length[0];

            for(size_t index = 1; index < length.size(); index++)
            {
                col2colPlan->outStride.push_back(col2colPlan->oDist);
                col2colPlan->oDist *= length[index];
            }
        }

        // B -> T
        if(parent->scheme == CS_L1D_TRTRT)
        {
            row2colPlan->inStride.push_back(parent->outStride[0]);
            row2colPlan->inStride.push_back(parent->outStride[0] * row2colPlan->length[0]);
            row2colPlan->inStride.push_back(parent->outStride[0] * row2colPlan->length[0]
                                            * row2colPlan->length[1]);
            row2colPlan->iDist = parent->oDist;

            for(size_t index = 1; index < parent->length.size(); index++)
            {
                row2colPlan->inStride.push_back(parent->outStride[index]);
            }
        }
        else
        {
            // we dont have B info here, need to assume packed data and descended
            // from 2D/3D
            row2colPlan->inStride.push_back(1);
            row2colPlan->inStride.push_back(row2colPlan->length[0]);
            row2colPlan->iDist = row2colPlan->length[0] * row2colPlan->length[1];

            for(size_t index = 1; index < length.size(); index++)
            {
                row2colPlan->inStride.push_back(row2colPlan->iDist);
                row2colPlan->iDist *= length[index];
            }
        }

        row2colPlan->outStride.push_back(outStride[0]);
        row2colPlan->outStride.push_back(outStride[0] * row2colPlan->length[1]);
        row2colPlan->oDist = oDist;

        for(size_t index = 1; index < length.size(); index++)
        {
            row2colPlan->outStride.push_back(outStride[index]);
        }
    }

    // special case for strided large 1D FFT with dist 1
    //
    // L1D_CC assumes consecutive sub-dimensional column-FFTs are
    // adjacent in memory, which makes column accesses efficient.
    // Strided L1D transforms break that assumption and have bad
    // performance.  But if dist is 1 then we can reorganize the
    // dimensions so the kernels use the batch dimension as the
    // adjacent one.
    //
    // Fused Bluestein is excluded: its stages' convolution buffer layouts
    // are set against the original geometry, which the reshape would break.
    if(iDist == 1 && oDist == 1 && col2colPlan->obOut == OB_TEMP
       && GetBluesteinType() != BT_MULTI_KERNEL_FUSED)
    {
        // hack the plan to put batch as second dimension since it moves
        // faster than the actual second dimension
        std::swap(col2colPlan->length.back(), col2colPlan->batch);
        col2colPlan->outputLength = {col2colPlan->length.back(), col2colPlan->length.front()};
        col2colPlan->iDist        = col2colPlan->inStride.back();
        col2colPlan->inStride     = {col2colPlan->inStride.back() * col2colPlan->batch, 1};
        // make output the same shape as input (even though it's going to
        // a temp buffer), so both read+write are coalesced the same
        col2colPlan->outStride                     = col2colPlan->inStride;
        col2colPlan->oDist                         = col2colPlan->iDist;
        col2colPlan->largeTwdBatchIsTransformCount = true;

        // again, make batch the second dimension
        std::swap(row2colPlan->length.back(), row2colPlan->batch);
        row2colPlan->outputLength = {row2colPlan->length.back(), row2colPlan->length.front()};
        row2colPlan->inStride     = {inStride.front(), 1};
        row2colPlan->iDist        = row2colPlan->length.front() * inStride.front();
        row2colPlan->oDist        = outStride.front();
        row2colPlan->outStride    = {1, row2colPlan->batch * outStride.front()};
    }
}

/*****************************************************
 * L1D_CRT  *
 *****************************************************/
void CRT1DNode::BuildTree_internal(SchemeTreeVec& child_scheme_trees)
{
    bool noSolution = child_scheme_trees.empty();

    // check schemes from solution map
    if(!noSolution)
    {
        if((child_scheme_trees.size() != 3)
           || (child_scheme_trees[0]->curScheme != CS_KERNEL_STOCKHAM_BLOCK_CC)
           || (child_scheme_trees[1]->curScheme != CS_KERNEL_STOCKHAM)
           || (child_scheme_trees[2]->curScheme != CS_KERNEL_TRANSPOSE))
        {
            throw std::runtime_error("CRT1DNode: Unexpected child scheme from solution map");
        }
    }

    size_t lenFactor1 = length.back();
    size_t lenFactor0 = length[0] / lenFactor1;
    if(lenFactor0 * lenFactor1 != length[0])
        throw std::runtime_error("L1D_CRT wrong factorization");
    length.pop_back();

    // first plan, column-to-column
    auto col2colPlan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_STOCKHAM_BLOCK_CC, this);
    // large1D flag to confirm we need multiply twiddle factor
    col2colPlan->large1D = length[0];
    col2colPlan->length.push_back(lenFactor1);
    col2colPlan->length.push_back(lenFactor0);
    col2colPlan->dimension = 1;
    for(size_t index = 1; index < length.size(); index++)
    {
        col2colPlan->length.push_back(length[index]);
    }
    col2colPlan->outputLength = col2colPlan->length;
    std::swap(col2colPlan->outputLength[0], col2colPlan->outputLength[1]);

    // second plan, row-to-row
    auto row2rowPlan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_STOCKHAM, this);
    row2rowPlan->length.push_back(lenFactor0);
    row2rowPlan->length.push_back(lenFactor1);
    row2rowPlan->dimension = 1;
    for(size_t index = 1; index < length.size(); index++)
    {
        row2rowPlan->length.push_back(length[index]);
    }
    // memo: A worth-noting try
    // row2rowPlan->allowOutofplace = false;

    // third plan, transpose
    auto transPlan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_TRANSPOSE, this);
    transPlan->length.push_back(lenFactor0);
    transPlan->length.push_back(lenFactor1);
    transPlan->dimension = 2;
    for(size_t index = 1; index < length.size(); index++)
    {
        transPlan->length.push_back(length[index]);
    }
    transPlan->SetTransposeOutputLength();

    // --------------------------------
    // Fuse Shims
    // --------------------------------
    auto RT
        = NodeFactory::CreateFuseShim(FT_STOCKHAM_WITH_TRANS, {row2rowPlan.get(), transPlan.get()});
    if(RT->IsSchemeFusable())
        fuseShims.emplace_back(std::move(RT));

    // --------------------------------
    // CRT
    // --------------------------------
    childNodes.emplace_back(std::move(col2colPlan));
    childNodes.emplace_back(std::move(row2rowPlan));
    childNodes.emplace_back(std::move(transPlan));
}

void CRT1DNode::AssignParams_internal()
{
    auto& col2colPlan = childNodes[0];
    auto& row2rowPlan = childNodes[1];
    auto& transPlan   = childNodes[2];

    if((obOut == OB_USER_OUT) || (obOut == OB_TEMP_CMPLX_FOR_REAL))
    {
        // B -> T
        col2colPlan->inStride.push_back(inStride[0] * col2colPlan->length[1]);
        col2colPlan->inStride.push_back(inStride[0]);
        col2colPlan->iDist = iDist;

        col2colPlan->outStride.push_back(col2colPlan->length[1]);
        col2colPlan->outStride.push_back(1);
        col2colPlan->oDist = length[0];

        for(size_t index = 1; index < length.size(); index++)
        {
            col2colPlan->inStride.push_back(inStride[index]);
            col2colPlan->outStride.push_back(col2colPlan->oDist);
            col2colPlan->oDist *= length[index];
        }

        // T -> T
        row2rowPlan->inStride.push_back(1);
        row2rowPlan->inStride.push_back(row2rowPlan->length[0]);
        row2rowPlan->iDist = length[0];

        for(size_t index = 1; index < length.size(); index++)
        {
            row2rowPlan->inStride.push_back(row2rowPlan->iDist);
            row2rowPlan->iDist *= length[index];
        }

        row2rowPlan->outStride = row2rowPlan->inStride;
        row2rowPlan->oDist     = row2rowPlan->iDist;

        // T -> B
        transPlan->inStride = row2rowPlan->outStride;
        transPlan->iDist    = row2rowPlan->oDist;

        transPlan->outStride.push_back(outStride[0] * (transPlan->length[1]));
        transPlan->outStride.push_back(outStride[0]);
        transPlan->oDist = oDist;

        for(size_t index = 1; index < length.size(); index++)
            transPlan->outStride.push_back(outStride[index]);
    }
    else
    {
        // a root node must output to OB_USER_OUT,
        // so if we're here, the parent must not be nullptr (not a root node)
        if(isRootNode())
            throw std::runtime_error("error: out-buffer mangled for root node (L1D_CRT)");

        // T -> B
        col2colPlan->inStride.push_back(inStride[0] * col2colPlan->length[1]);
        col2colPlan->inStride.push_back(inStride[0]);
        col2colPlan->iDist = iDist;

        for(size_t index = 1; index < length.size(); index++)
            col2colPlan->inStride.push_back(inStride[index]);

        if(parent->scheme == CS_L1D_TRTRT)
        {
            col2colPlan->outStride.push_back(parent->outStride[0] * col2colPlan->length[1]);
            col2colPlan->outStride.push_back(parent->outStride[0]);
            col2colPlan->outStride.push_back(parent->outStride[0] * col2colPlan->length[1]
                                             * col2colPlan->length[0]);
            col2colPlan->oDist = parent->oDist;

            for(size_t index = 1; index < parent->length.size(); index++)
                col2colPlan->outStride.push_back(parent->outStride[index]);
        }
        else
        {
            // we dont have B info here, need to assume packed data and descended
            // from 2D/3D
            assert(parent->outStride[0] == 1);
            for(size_t index = 1; index < parent->length.size(); index++)
                assert(parent->outStride[index]
                       == (parent->outStride[index - 1] * parent->length[index - 1]));

            col2colPlan->outStride.push_back(col2colPlan->length[1]);
            col2colPlan->outStride.push_back(1);
            col2colPlan->oDist = col2colPlan->length[1] * col2colPlan->length[0];

            for(size_t index = 1; index < length.size(); index++)
            {
                col2colPlan->outStride.push_back(col2colPlan->oDist);
                col2colPlan->oDist *= length[index];
            }
        }

        // B -> B
        if(parent->scheme == CS_L1D_TRTRT)
        {
            row2rowPlan->inStride.push_back(parent->outStride[0]);
            row2rowPlan->inStride.push_back(parent->outStride[0] * row2rowPlan->length[0]);
            row2rowPlan->inStride.push_back(parent->outStride[0] * row2rowPlan->length[0]
                                            * row2rowPlan->length[1]);
            row2rowPlan->iDist = parent->oDist;

            for(size_t index = 1; index < parent->length.size(); index++)
                row2rowPlan->inStride.push_back(parent->outStride[index]);
        }
        else
        {
            // we dont have B info here, need to assume packed data and descended
            // from 2D/3D
            row2rowPlan->inStride.push_back(1);
            row2rowPlan->inStride.push_back(row2rowPlan->length[0]);
            row2rowPlan->iDist = row2rowPlan->length[0] * row2rowPlan->length[1];

            for(size_t index = 1; index < length.size(); index++)
            {
                row2rowPlan->inStride.push_back(row2rowPlan->iDist);
                row2rowPlan->iDist *= length[index];
            }
        }

        row2rowPlan->outStride = row2rowPlan->inStride;
        row2rowPlan->oDist     = row2rowPlan->iDist;

        // B -> T
        transPlan->inStride = row2rowPlan->outStride;
        transPlan->iDist    = row2rowPlan->oDist;

        transPlan->outStride.push_back(outStride[0] * transPlan->length[1]);
        transPlan->outStride.push_back(outStride[0]);
        transPlan->oDist = oDist;

        for(size_t index = 1; index < length.size(); index++)
            transPlan->outStride.push_back(outStride[index]);
    }
}

// Leaf Node..
/*****************************************************
 * CS_KERNEL_STOCKHAM  *
 *****************************************************/
void Stockham1DNode::SetupGridParam_internal(GridParam& gp)
{
    auto kernel = GetKernel();

    bwd = kernel.transforms_per_block;
    wgs = kernel.workgroup_size;

    SetStockhamGrid(gp);

    // we don't even need lds (kernel_1,2,3,4,5,6,7,10,11,13,17) since we don't use them at all
    // TODO: we can even use swizzle to do the butterfly shuffle if threads_per_transform[0] <= warpSize
    //       such as kernel_8 = [4, 2] can probably gain some perf.
    if(kernel.threads_per_transform[0] <= deviceProp.warpSize && ebtype == EmbeddedType::NONE
       && kernel.factors.size() == 1)
        lds = 0;
    else
    {
        const auto lds_padding = ebtype != EmbeddedType::NONE ? 1 : 0;

        lds = (length[0] + lds_padding) * bwd;
    }
}

std::pair<size_t, unsigned int> Stockham1DNode::StockhamLaunchSize() const
{
    const auto kernel = GetKernel();
    return {DivRoundingUp<size_t>(product(length.begin() + 1, length.end()) * batch,
                                  kernel.transforms_per_block),
            kernel.workgroup_size};
}

bool Stockham1DNode::CreateDeviceResources()
{
    twd_attach_halfN = (ebtype != EmbeddedType::NONE);
    return LeafNode::CreateDeviceResources();
}

std::vector<size_t> Stockham1DNode::CollapsibleDims()
{
    // do not collapse on multi-kernel fused Bluestein nodes
    if(GetBluesteinType() == BT_MULTI_KERNEL_FUSED)
        return {};

    // fastest dim is FFT, the rest is collapsible
    std::vector<size_t> ret(length.size() - 1);
    std::iota(ret.begin(), ret.end(), 1);
    return ret;
}

/*****************************************************
 * CS_KERNEL_STOCKHAM_PP  *
 *****************************************************/
void StockhamPP1DNode::SetupGridParam_internal(GridParam& gp)
{
    auto kernel = GetKernel();

    bwd = kernel.transforms_per_block;
    wgs = kernel.workgroup_size;

    // same launch size as Stockham1DNode
    SetStockhamGrid(gp);

    const auto lds_padding = ebtype != EmbeddedType::NONE ? 1 : 0;

    lds = (length[0] + lds_padding) * bwd;
}

bool StockhamPP1DNode::CreateDeviceResources()
{
    return CreatePartialPassDeviceResources(length[ppOffDim]);
}

std::vector<size_t> StockhamPP1DNode::CollapsibleDims()
{
    // do not collapse on partial-pass nodes
    return {};
}

/*****************************************************
 * SBCC  *
 *****************************************************/
bool SBCCNode::KernelCheck(std::vector<FMKey>& kernel_keys)
{
    bool res = LeafNode::KernelCheck(kernel_keys);
    if(!res)
        return false;

    if(large1D > 0)
    {
        auto kernel    = GetKernel();
        largeTwd3Steps = kernel.use_3steps_large_twd;
        get_large_twd_base_steps(large1D, largeTwd3Steps, largeTwdBase, ltwdSteps);
    }

    // if we are doing tuning or running with the tuned solution, we have the specified_key.
    // we must directly run the kernel with the exact setting as the config
    // without the hardcoded tuning
    if(specified_key != nullptr)
    {
        InitIntrinsicMode();
        return true;
    }

    // hardocded-tuning according to benchmark
    TuneDirectRegType();

    // check if we can use buffer instr
    InitIntrinsicMode();
    // hardocded-tuning according to benchmark
    TuneIntrinsicMode();

    return true;
}

void SBCCNode::TuneDirectRegType()
{
    // half precision has not been tested yet, disable it for now.
    if(precision == rocfft_precision_half)
    {
        dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
        return;
    }

    // for Navi, Haven't tested all.
    if(is_device_gcn_arch(deviceProp, "gfx1030"))
    {
        if((length[0] != 64) && (length[0] != 81) && (length[0] != 200) && (length[0] != 100)
           && (length[0] != 168))
            dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
    else if(is_device_gcn_arch(deviceProp, "gfx908"))
    {
        // bad results from benchmark:
        // {125,sp}, {192,sp}, {216,sp}, {224,sp/dp}, {240,sp}, {243,sp}, {343,dp}
        // 100 and 168 can be better if enable half-lds
        std::map<rocfft_precision, std::set<size_t>> exceptions
            = {{rocfft_precision_single, {125, 192, 216, 224, 240, 243}},
               {rocfft_precision_double, {224, 343}}};
        if(length_excepted(exceptions, precision, length[0]))
            dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
    else if(is_device_gcn_arch(deviceProp, "gfx90a"))
    {
        // bad results from benchmark:
        // {125,sp/dp}, {192,sp}, {200,sp}, {216,sp}, {224,sp/dp}, {240,sp}, {243,dp}
        // 100 and 168 can be better if enable half-lds
        std::map<rocfft_precision, std::set<size_t>> exceptions
            = {{rocfft_precision_single, {125, 192, 216, 200, 224, 240}},
               {rocfft_precision_double, {125, 224, 243}}};
        if(length_excepted(exceptions, precision, length[0]))
            dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
}

void SBCCNode::InitIntrinsicMode()
{
    // 1. General rejections: (Guard) buffer instructions use 32-bit byte offsets, so check
    //    the full accessed footprint (not just iDist * batch, which CollapseContiguousDims
    //    can shrink below stride[0] * length[0]).
    // 2. half precision has not been tested yet, disable it for now.
    const auto elemSize = complex_type_size(precision);
    if(((static_cast<uint64_t>(MaxKernelIndex(io_data_label::INPUT)) + 1) * elemSize >= 0xFFFFFFFF)
       || ((static_cast<uint64_t>(MaxKernelIndex(io_data_label::OUTPUT)) + 1) * elemSize
           >= 0xFFFFFFFF)
       || (precision == rocfft_precision_half))
    {
        intrinsicMode = IntrinsicAccessType::DISABLE_BOTH;
        return;
    }

    // case 1: is running tuning or a tuned solution, then use the setting in the config
    if(specified_key != nullptr)
    {
        auto& config  = (*specified_key.get()).kernel_config;
        intrinsicMode = (config.intrinsic_buffer_inst) ? IntrinsicAccessType::ENABLE_BOTH
                                                       : IntrinsicAccessType::DISABLE_BOTH;
        return;
    }

    // case 2: un-tuned: auto decision: try to use buffer instruction as possible
    if(dir2regMode == TRY_ENABLE_IF_SUPPORT)
    {
        if(placement == rocfft_placement_inplace)
            intrinsicMode = IntrinsicAccessType::ENABLE_LOAD_ONLY;
        else
            intrinsicMode = IntrinsicAccessType::ENABLE_BOTH;
    }
}

// NB: remember set this value at this point instead of SetupGridParam_internal()
//     since we might need to pass this value to RTC generator
void SBCCNode::TuneIntrinsicMode()
{
    // already disabled
    if(intrinsicMode == IntrinsicAccessType::DISABLE_BOTH)
        return;

    // hardcoded turn-off in some exception cases
    // 1. currently we only enable this on 906, 908, 1030. TODO- test on 90a
    if((is_device_gcn_arch(deviceProp, "gfx906") == false)
       && (is_device_gcn_arch(deviceProp, "gfx908") == false)
       && (is_device_gcn_arch(deviceProp, "gfx1030") == false))
    {
        intrinsicMode = IntrinsicAccessType::DISABLE_BOTH;
    }
    // 2. exception cases on 906. Based on benchmark results
    else if(is_device_gcn_arch(deviceProp, "gfx906"))
    {
        // bad results from benchmark:
        // {96,sp}, {125,sp}, {192,sp/dp}, {240,dp}, {256,sp/dp}, {343,sp/dp}
        std::map<rocfft_precision, std::set<size_t>> exceptions
            = {{rocfft_precision_single, {96, 125, 192, 256, 343}},
               {rocfft_precision_double, {192, 240, 256, 343}}};
        if(length_excepted(exceptions, precision, length[0]))
            intrinsicMode = IntrinsicAccessType::DISABLE_BOTH;
    }
    // 3. exception cases on 908. Based on benchmark results
    else if(is_device_gcn_arch(deviceProp, "gfx908"))
    {
        // bad results from benchmark:
        // {104,sp/dp}, {192,dp}, {240,dp}, {289,sp}
        std::map<rocfft_precision, std::set<size_t>> exceptions
            = {{rocfft_precision_single, {104, 289}}, {rocfft_precision_double, {104, 192, 240}}};
        if(length_excepted(exceptions, precision, length[0]))
            intrinsicMode = IntrinsicAccessType::DISABLE_BOTH;
    }
}

void SBCCNode::SetupGridParam_internal(GridParam& gp)
{
    auto kernel = GetKernel();
    bwd         = kernel.transforms_per_block;
    wgs         = kernel.workgroup_size;

    lds = length[0] * bwd;

    SetStockhamGrid(gp);
}

std::pair<size_t, unsigned int> SBCCNode::StockhamLaunchSize() const
{
    const auto kernel = GetKernel();
    return {DivRoundingUp<size_t>(length[1], kernel.transforms_per_block)
                * product(length.begin() + 2, length.end()) * batch,
            kernel.workgroup_size};
}

std::vector<size_t> SBCCNode::CollapsibleDims()
{
    // do not collapse on multi-kernel fused Bluestein nodes
    if(GetBluesteinType() == BT_MULTI_KERNEL_FUSED)
        return {};

    // second-fastest dim is FFT, higher dims are collapsible
    std::vector<size_t> ret(length.size() - 2);
    std::iota(ret.begin(), ret.end(), 2);
    return ret;
}

/*****************************************************
 * SBCC Partial-Pass *
 *****************************************************/

void SBCCPPNode::SetupGridParam_internal(GridParam& gp)
{
    auto kernel = GetKernel();

    bwd = kernel.transforms_per_block;
    wgs = kernel.workgroup_size;

    lds = length[0] * bwd;

    // Grid arrangement is different than regular SBCC
    // for improved global memory access patterns.  A block covers every
    // off-dimension point that this kernel's partial pass transforms.
    lds *= product(kernelFactorsPP.begin(), kernelFactorsPP.end());

    SetStockhamGrid(gp);
}

std::pair<size_t, unsigned int> SBCCPPNode::StockhamLaunchSize() const
{
    const auto kernel = GetKernel();
    const auto factor = product(kernelFactorsPP.begin(), kernelFactorsPP.end());
    return {DivRoundingUp<size_t>(length[1], kernel.transforms_per_block)
                * product(length.begin() + 2, length.end()) * batch / factor,
            static_cast<unsigned int>(kernel.workgroup_size * factor)};
}

bool SBCCPPNode::CreateDeviceResources()
{
    // this node's length is rotated so that its own transform dimension comes
    // first, which shifts ppOffDim (a plan dimension) one slot to the right
    return CreatePartialPassDeviceResources(length[(ppOffDim + 1) % length.size()]);
}

std::vector<size_t> SBCCPPNode::CollapsibleDims()
{
    // do not collapse on partial-pass nodes
    return {};
}

/*****************************************************
 * SBRC  *
 *****************************************************/
FMKey SBRCNode::GetKernelKey() const
{
    if(specified_key)
        return *specified_key.get();

    // NB: Need to make sure that sbrcTranstype has the correct value
    if(sbrcTranstype == SBRC_TRANSPOSE_TYPE::NONE)
    {
        // find the base kernel at first
        FMKey baseKey(length[0], precision, scheme, TILE_ALIGNED);
        // if we have the base kernel, then we set the exact sbrc_trans_type and return the real key
        // if we don't, then we simply return a key with NONE sbrc_trans_type
        // which will make KernelCheck() trigger an exception
        if(pool.has_function(baseKey))
        {
            auto bwd      = pool.get_kernel(baseKey).transforms_per_block;
            sbrcTranstype = sbrc_transpose_type(bwd);
        }
    }

    return FMKey(length[0], precision, scheme, sbrcTranstype);
}

bool SBRCNode::KernelCheck(std::vector<FMKey>& kernel_keys)
{
    bool res = LeafNode::KernelCheck(kernel_keys);
    if(!res)
        return false;

    // if we are doing tuning or running with the tuned solution, we have the specified_key.
    // we must directly run the kernel with the exact setting as the config
    // without the hardcoded tuning
    if(specified_key != nullptr)
        return true;

    // hardocded-tuning according to benchmark
    TuneDirectRegType();

    return true;
}

void SBRCNode::TuneDirectRegType()
{
    // half precision has not been tested yet, disable it for now.
    if(precision == rocfft_precision_half)
    {
        dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
        return;
    }

    if(is_device_gcn_arch(deviceProp, "gfx906"))
    {
        // bad results from benchmark:
        // {49,sp}, {128,sp}, {64,dp}, {81,dp}, {100,dp}
        std::map<rocfft_precision, std::set<size_t>> exceptions
            = {{rocfft_precision_single, {49, 128}}, {rocfft_precision_double, {64, 81, 100}}};
        if(length_excepted(exceptions, precision, length[0]))
            dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
    else if(is_device_gcn_arch(deviceProp, "gfx908"))
    {
        // bad results from benchmark:
        // {81,sp}, {100,sp}, {128,sp/dp}, {192,sp}, {200,sp}, {512,sp}, {125,dp}
        std::map<rocfft_precision, std::set<size_t>> exceptions
            = {{rocfft_precision_single, {81, 100, 128, 192, 200, 512}},
               {rocfft_precision_double, {125, 128}}};
        if(length_excepted(exceptions, precision, length[0]))
            dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
    else if(is_device_gcn_arch(deviceProp, "gfx90a"))
    {
        // bad results from benchmark:
        // {49,sp}, {81,sp/dp}, {100,sp/dp}, {125,sp/dp}, {200,sp}, {512,sp}, {64,dp}
        std::map<rocfft_precision, std::set<size_t>> exceptions
            = {{rocfft_precision_single, {49, 81, 100, 125, 200, 512}},
               {rocfft_precision_double, {64, 81, 100, 125}}};
        if(length_excepted(exceptions, precision, length[0]))
            dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
    // we don't enable the features for others
    else
    {
        dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
}

void SBRCNode::SetupGridParam_internal(GridParam& gp)
{
    // sbrcTransType has already been assigned in KernelCheck();
    auto kernel = pool.get_kernel(GetKernelKey());
    bwd         = kernel.transforms_per_block;
    wgs         = kernel.workgroup_size;
    lds         = length[0] * bwd;
    SetStockhamGrid(gp);
}

std::pair<size_t, unsigned int> SBRCNode::StockhamLaunchSize() const
{
    const auto kernel = pool.get_kernel(GetKernelKey());
    return {DivRoundingUp<size_t>(length[1], kernel.transforms_per_block)
                * product(length.begin() + 2, length.end()) * batch,
            kernel.workgroup_size};
}

SBRC_TRANSPOSE_TYPE SBRCNode::sbrc_transpose_type(unsigned int blockWidth) const
{
    auto alignment_dimension = length[1];
    return (alignment_dimension % blockWidth == 0) ? TILE_ALIGNED : TILE_UNALIGNED;
}

/*****************************************************
 * SBCR  *
 *****************************************************/
bool SBCRNode::KernelCheck(std::vector<FMKey>& kernel_keys)
{
    bool res = LeafNode::KernelCheck(kernel_keys);
    if(!res)
        return false;

    // if we are doing tuning or running with the tuned solution, we have the specified_key.
    // we must directly run the kernel with the exact setting as the config
    // without the hardcoded tuning
    if(specified_key != nullptr)
    {
        InitIntrinsicMode();
        return true;
    }

    // hardocded-tuning according to benchmark
    TuneDirectRegType();

    // check if we can use buffer instr
    InitIntrinsicMode();
    // hardocded-tuning according to benchmark
    TuneIntrinsicMode();

    return true;
}

void SBCRNode::TuneDirectRegType()
{
    // half precision has not been tested yet, disable it for now.
    if(precision == rocfft_precision_half)
    {
        dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
        return;
    }

    // switch on/off according to the arch
    // tweaking the setting based on the benchmark results.

    // so far, we've only tested on gfx908, 90a. Navi and MI50 even don't use SBCR
    if(!is_device_gcn_arch(deviceProp, "gfx908") && !is_device_gcn_arch(deviceProp, "gfx90a"))
    {
        dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
    // 90a has a exception, 908 seems good
    if(is_device_gcn_arch(deviceProp, "gfx90a"))
    {
        // {200,sp} is bad
        if(length[0] == 200 && precision == rocfft_precision_single)
            dir2regMode = FORCE_OFF_OR_NOT_SUPPORT;
    }
}

void SBCRNode::InitIntrinsicMode()
{
    // 1. General rejections: (Guard) buffer instructions use 32-bit byte offsets, so check
    //    the full accessed footprint (not just iDist * batch).
    // 2. half precision has not been tested yet, disable it for now.
    const auto elemSize = complex_type_size(precision);
    if(((static_cast<uint64_t>(MaxKernelIndex(io_data_label::INPUT)) + 1) * elemSize >= 0xFFFFFFFF)
       || ((static_cast<uint64_t>(MaxKernelIndex(io_data_label::OUTPUT)) + 1) * elemSize
           >= 0xFFFFFFFF)
       || (precision == rocfft_precision_half))
    {
        intrinsicMode = IntrinsicAccessType::DISABLE_BOTH;
        return;
    }

    // case 1: is running tuning or a tuned solution, then use the setting in the config
    if(specified_key != nullptr)
    {
        auto& config  = (*specified_key.get()).kernel_config;
        intrinsicMode = (config.intrinsic_buffer_inst) ? IntrinsicAccessType::ENABLE_BOTH
                                                       : IntrinsicAccessType::DISABLE_BOTH;
        return;
    }

    // case 2: un-tuned: auto decision: try to use buffer instruction as possible
    if(dir2regMode == TRY_ENABLE_IF_SUPPORT)
    {
        intrinsicMode = IntrinsicAccessType::ENABLE_BOTH;
    }
}

// NB: remember set this value at this point instead of SetupGridParam_internal()
//     since we might need to pass this value to RTC generator
void SBCRNode::TuneIntrinsicMode()
{
    // already disabled
    if(intrinsicMode == IntrinsicAccessType::DISABLE_BOTH)
        return;

    // hardcoded turn-off in some exception cases
    // 1. currently we only enable this on 908. TODO- test on 90a
    if(is_device_gcn_arch(deviceProp, "gfx908") == false)
    {
        intrinsicMode = IntrinsicAccessType::DISABLE_BOTH;
    }
}

void SBCRNode::SetupGridParam_internal(GridParam& gp)
{
    auto kernel = pool.get_kernel(GetKernelKey());
    wgs         = kernel.workgroup_size;
    bwd         = kernel.transforms_per_block;

    const auto lds_padding = ebtype != EmbeddedType::NONE ? 1 : 0;

    lds = (length[0] + lds_padding) * bwd;
    SetStockhamGrid(gp);
}

std::pair<size_t, unsigned int> SBCRNode::StockhamLaunchSize() const
{
    const auto kernel = pool.get_kernel(GetKernelKey());
    return {DivRoundingUp<size_t>(length[1], kernel.transforms_per_block)
                * product(length.begin() + 2, length.end()) * batch,
            kernel.workgroup_size};
}

bool SBCRNode::CreateDeviceResources()
{
    twd_attach_halfN = (ebtype != EmbeddedType::NONE);
    return LeafNode::CreateDeviceResources();
}
