#pragma once

#include <flatbuffers/flatbuffers.h>
#include <hip/hip_runtime.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/EngineManager.hpp>
#include <hipdnn_plugin_sdk/ExecutionContextBase.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginBaseTypes.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace jitkc_plugin
{

struct Settings
{
    int placeholder = 0;
};

struct Handle;

struct Context : HipdnnEnginePluginExecutionContext,
                 hipdnn_plugin_sdk::ExecutionContextBase<Handle, Settings>
{
};

struct Container;

struct Handle : HipdnnEnginePluginHandle
{
    Handle() = default;
    ~Handle() override = default;

    void setStream(hipStream_t stream)
    {
        _stream = stream;
    }

    hipStream_t getStream() const
    {
        return _stream;
    }

    std::shared_ptr<Container> container;

    hipdnn_plugin_sdk::EngineManager<Handle, Settings, Context>& getEngineManager() const;

    void storeEngineDetailsDetachedBuffer(const void* ptr,
                                          std::unique_ptr<flatbuffers::DetachedBuffer> buffer)
    {
        _engineDetailsBuffers[ptr] = std::move(buffer);
    }

    void removeEngineDetailsDetachedBuffer(const void* ptr)
    {
        _engineDetailsBuffers.erase(ptr);
    }

private:
    hipStream_t _stream = nullptr;
    std::unordered_map<const void*, std::unique_ptr<flatbuffers::DetachedBuffer>>
        _engineDetailsBuffers;
};

struct ConvProblem
{
    int64_t xUid = 0;
    int64_t wUid = 0;
    int64_t yUid = 0;

    bool isFp16 = false;
    bool isFp32 = false;
    bool is3d = false;
    bool isNhwc = false;

    int64_t N = 1, C = 1, D = 1, H = 1, W = 1;
    int64_t K = 1, G = 1, T = 1, R = 1, S = 1;
    int64_t Z = 1, P = 1, Q = 1;
    int64_t padD = 0, padH = 0, padW = 0;
    int64_t postPadD = 0, postPadH = 0, postPadW = 0;
    int64_t strideD = 1, strideH = 1, strideW = 1;
    int64_t dilD = 1, dilH = 1, dilW = 1;

    static bool isChannelsLast(const std::vector<int64_t>& dims,
                               const std::vector<int64_t>& strides)
    {
        if(dims.size() != strides.size() || dims.size() < 4)
            return false;
        // Channel dim is index 1; in NHWC/NDHWC, stride[1] == 1 (or C == 1)
        if(strides[1] != 1)
            return false;
        int64_t C = dims[1];
        if(dims.size() == 4)
        {
            // N, C, H, W -> NHWC strides: [H*W*C, 1, W*C, C]
            return strides[3] == C && strides[2] == dims[3] * C;
        }
        if(dims.size() == 5)
        {
            // N, C, D, H, W -> NDHWC strides: [D*H*W*C, 1, H*W*C, W*C, C]
            return strides[4] == C && strides[3] == dims[4] * C
                   && strides[2] == dims[3] * dims[4] * C;
        }
        return false;
    }

    static bool parse(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                      ConvProblem& out)
    {
        if(!opGraph.isValid() || opGraph.nodeCount() != 1)
            return false;

        const auto& node = opGraph.getNode(0);
        if(node.attributes_type()
           != hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes)
        {
            return false;
        }
        const auto* conv = node.attributes_as_ConvolutionFwdAttributes();
        if(!conv)
            return false;

        const auto& tensorMap = opGraph.getTensorMap();
        auto itX = tensorMap.find(conv->x_tensor_uid());
        auto itW = tensorMap.find(conv->w_tensor_uid());
        auto itY = tensorMap.find(conv->y_tensor_uid());
        if(itX == tensorMap.end() || itW == tensorMap.end() || itY == tensorMap.end())
            return false;

        const auto* xT = itX->second;
        const auto* wT = itW->second;
        const auto* yT = itY->second;
        if(!xT || !wT || !yT || !xT->dims() || !wT->dims() || !yT->dims() || !xT->strides()
           || !wT->strides() || !yT->strides())
        {
            return false;
        }

        auto dt = xT->data_type();
        if(wT->data_type() != dt || yT->data_type() != dt)
            return false;
        out.isFp16 = (dt == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
        out.isFp32 = (dt == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
        if(!out.isFp16 && !out.isFp32)
            return false;

        size_t rank = xT->dims()->size();
        if((rank != 4 && rank != 5) || wT->dims()->size() != rank || yT->dims()->size() != rank)
            return false;

        std::vector<int64_t> xDims(xT->dims()->begin(), xT->dims()->end());
        std::vector<int64_t> xStrides(xT->strides()->begin(), xT->strides()->end());
        std::vector<int64_t> wDims(wT->dims()->begin(), wT->dims()->end());
        std::vector<int64_t> wStrides(wT->strides()->begin(), wT->strides()->end());
        std::vector<int64_t> yDims(yT->dims()->begin(), yT->dims()->end());
        std::vector<int64_t> yStrides(yT->strides()->begin(), yT->strides()->end());

        out.isNhwc = isChannelsLast(xDims, xStrides) && isChannelsLast(wDims, wStrides)
                     && isChannelsLast(yDims, yStrides);

        out.xUid = conv->x_tensor_uid();
        out.wUid = conv->w_tensor_uid();
        out.yUid = conv->y_tensor_uid();

        out.is3d = (rank == 5);
        out.N = xDims[0];
        out.C = xDims[1];
        out.K = yDims[1];
        int64_t cpg = wDims[1];
        if(cpg <= 0 || out.C % cpg != 0)
            return false;
        out.G = out.C / cpg;

        if(!out.is3d)
        {
            out.D = 1;
            out.H = xDims[2];
            out.W = xDims[3];
            out.T = 1;
            out.R = wDims[2];
            out.S = wDims[3];
            out.Z = 1;
            out.P = yDims[2];
            out.Q = yDims[3];

            if(!conv->pre_padding() || conv->pre_padding()->size() != 2 || !conv->post_padding()
               || conv->post_padding()->size() != 2 || !conv->stride() || conv->stride()->size() != 2
               || !conv->dilation() || conv->dilation()->size() != 2)
                return false;

            out.padH = conv->pre_padding()->Get(0);
            out.padW = conv->pre_padding()->Get(1);
            out.postPadH = conv->post_padding()->Get(0);
            out.postPadW = conv->post_padding()->Get(1);
            out.strideH = conv->stride()->Get(0);
            out.strideW = conv->stride()->Get(1);
            out.dilH = conv->dilation()->Get(0);
            out.dilW = conv->dilation()->Get(1);
        }
        else
        {
            out.D = xDims[2];
            out.H = xDims[3];
            out.W = xDims[4];
            out.T = wDims[2];
            out.R = wDims[3];
            out.S = wDims[4];
            out.Z = yDims[2];
            out.P = yDims[3];
            out.Q = yDims[4];

            if(!conv->pre_padding() || conv->pre_padding()->size() != 3 || !conv->post_padding()
               || conv->post_padding()->size() != 3 || !conv->stride() || conv->stride()->size() != 3
               || !conv->dilation() || conv->dilation()->size() != 3)
                return false;

            out.padD = conv->pre_padding()->Get(0);
            out.padH = conv->pre_padding()->Get(1);
            out.padW = conv->pre_padding()->Get(2);
            out.postPadD = conv->post_padding()->Get(0);
            out.postPadH = conv->post_padding()->Get(1);
            out.postPadW = conv->post_padding()->Get(2);
            out.strideD = conv->stride()->Get(0);
            out.strideH = conv->stride()->Get(1);
            out.strideW = conv->stride()->Get(2);
            out.dilD = conv->dilation()->Get(0);
            out.dilH = conv->dilation()->Get(1);
            out.dilW = conv->dilation()->Get(2);
        }
        return true;
    }
};

inline void* findBufferPtr(const hipdnnPluginDeviceBuffer_t* buffers, uint32_t count, int64_t uid)
{
    for(uint32_t i = 0; i < count; ++i)
    {
        if(buffers[i].uid == uid)
            return buffers[i].ptr;
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
        "Missing device buffer for tensor uid " + std::to_string(uid));
}

inline void buildEngineDetails(Handle& handle, int64_t engineId, hipdnnPluginConstData_t& detailsOut)
{
    flatbuffers::FlatBufferBuilder builder;
    auto detailsOffset
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineDetails(builder, engineId);
    builder.Finish(detailsOffset);
    auto detached = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
    detailsOut.ptr = detached->data();
    detailsOut.size = detached->size();
    handle.storeEngineDetailsDetachedBuffer(detailsOut.ptr, std::move(detached));
}

} // namespace jitkc_plugin
