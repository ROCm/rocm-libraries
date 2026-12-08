#include <cstdint>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipdnn_backend.h>
#include <hipdnn_frontend.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#define CHECK_HIP(call)                                                                      \
    do                                                                                       \
    {                                                                                        \
        hipError_t err = (call);                                                             \
        if(err != hipSuccess)                                                                \
        {                                                                                    \
            std::cerr << "HIP error " << hipGetErrorString(err) << " at " << __LINE__ << "\n"; \
            return 2;                                                                        \
        }                                                                                    \
    } while(0)

#define CHECK_FE(expr)                                                                       \
    do                                                                                       \
    {                                                                                        \
        auto err = (expr);                                                                   \
        if(err.is_bad())                                                                     \
        {                                                                                    \
            std::cerr << "hipdnn_frontend error: " << err.get_message() << " at " << __LINE__ \
                      << "\n";                                                               \
            return 3;                                                                        \
        }                                                                                    \
    } while(0)

int main(int argc, char** argv)
{
    if(argc < 12)
    {
        std::cerr << "Usage: " << argv[0]
                  << " <plugin_dll> <N> <C> <H> <W> <K> <R> <S> <pad> <stride> <G> [dump_y_path]\n";
        return 1;
    }

    const char* pluginPath = argv[1];
    int64_t N = std::stoll(argv[2]);
    int64_t C = std::stoll(argv[3]);
    int64_t H = std::stoll(argv[4]);
    int64_t W = std::stoll(argv[5]);
    int64_t K = std::stoll(argv[6]);
    int64_t R = std::stoll(argv[7]);
    int64_t S = std::stoll(argv[8]);
    int64_t pad = std::stoll(argv[9]);
    int64_t stride = std::stoll(argv[10]);
    int64_t G = std::stoll(argv[11]);
    const char* dumpPath = (argc >= 13) ? argv[12] : nullptr;

    int64_t cpg = C / G;
    int64_t P = (H + 2 * pad - R) / stride + 1;
    int64_t Q = (W + 2 * pad - S) / stride + 1;

    hipdnnStatus_t st = hipdnnSetEnginePluginPaths_ext(1, &pluginPath, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    if(st != HIPDNN_STATUS_SUCCESS)
    {
        std::cerr << "hipdnnSetEnginePluginPaths_ext failed: " << st << "\n";
        return 4;
    }

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    hipdnnHandle_t handle = nullptr;
    st = hipdnnCreate(&handle);
    if(st != HIPDNN_STATUS_SUCCESS)
    {
        std::cerr << "hipdnnCreate failed: " << st << "\n";
        return 5;
    }
    hipdnnSetStream(handle, stream);

    using namespace hipdnn_frontend;
    using namespace hipdnn_frontend::graph;

    auto tBuild0 = std::chrono::high_resolution_clock::now();

    Graph graph;
    graph.set_io_data_type(DataType::HALF)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    auto x = std::make_shared<TensorAttributes>();
    x->set_uid(1)
        .set_name("x")
        .set_data_type(DataType::HALF)
        .set_dim({N, C, H, W})
        .set_stride({H * W * C, 1, W * C, C});

    auto w = std::make_shared<TensorAttributes>();
    w->set_uid(2)
        .set_name("w")
        .set_data_type(DataType::HALF)
        .set_dim({K, cpg, R, S})
        .set_stride({R * S * cpg, 1, S * cpg, cpg});

    ConvFpropAttributes convAttr;
    convAttr.set_name("conv_fprop")
        .set_pre_padding({pad, pad})
        .set_post_padding({pad, pad})
        .set_stride({stride, stride})
        .set_dilation({1, 1});

    auto y = graph.conv_fprop(x, w, convAttr);
    y->set_uid(3)
        .set_name("y")
        .set_output(true)
        .set_data_type(DataType::HALF)
        .set_dim({N, K, P, Q})
        .set_stride({P * Q * K, 1, Q * K, K});

    CHECK_FE(graph.validate());
    CHECK_FE(graph.build_operation_graph(handle));
    CHECK_FE(graph.create_execution_plans({HeuristicMode::FALLBACK}));
    CHECK_FE(graph.check_support());
    CHECK_FE(graph.build_plans());

    auto tBuild1 = std::chrono::high_resolution_clock::now();
    double planMs = std::chrono::duration<double, std::milli>(tBuild1 - tBuild0).count();

    int64_t wsSize = 0;
    CHECK_FE(graph.get_workspace_size(wsSize));

    size_t xCount = size_t(N) * C * H * W;
    size_t wCount = size_t(K) * cpg * R * S;
    size_t yCount = size_t(N) * K * P * Q;

    std::vector<__half> hx(xCount), hw(wCount), hy(yCount);
    for(size_t i = 0; i < xCount; ++i)
        hx[i] = __float2half(0.5f * std::sin(float(int64_t(i % 97) - 48) * 0.13f));
    for(size_t i = 0; i < wCount; ++i)
        hw[i] = __float2half(0.25f * std::cos(float(int64_t(i % 89) - 44) * 0.17f));

    void *dx = nullptr, *dw = nullptr, *dy = nullptr, *dws = nullptr;
    CHECK_HIP(hipMalloc(&dx, xCount * sizeof(__half)));
    CHECK_HIP(hipMalloc(&dw, wCount * sizeof(__half)));
    CHECK_HIP(hipMalloc(&dy, yCount * sizeof(__half)));
    if(wsSize > 0)
        CHECK_HIP(hipMalloc(&dws, size_t(wsSize)));

    CHECK_HIP(hipMemcpy(dx, hx.data(), xCount * sizeof(__half), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), wCount * sizeof(__half), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dy, 0, yCount * sizeof(__half)));

    std::unordered_map<int64_t, void*> variantPack = {{1, dx}, {2, dw}, {3, dy}};

    // Warmup
    for(int i = 0; i < 5; ++i)
        CHECK_FE(graph.execute(handle, variantPack, dws));
    CHECK_HIP(hipStreamSynchronize(stream));

    hipEvent_t ev0, ev1;
    CHECK_HIP(hipEventCreate(&ev0));
    CHECK_HIP(hipEventCreate(&ev1));
    CHECK_HIP(hipEventRecord(ev0, stream));
    const int iters = 30;
    for(int i = 0; i < iters; ++i)
        CHECK_FE(graph.execute(handle, variantPack, dws));
    CHECK_HIP(hipEventRecord(ev1, stream));
    CHECK_HIP(hipEventSynchronize(ev1));

    float totalMs = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&totalMs, ev0, ev1));
    double avgMs = double(totalMs) / iters;

    CHECK_HIP(hipMemcpy(hy.data(), dy, yCount * sizeof(__half), hipMemcpyDeviceToHost));
    if(dumpPath)
    {
        std::ofstream ofs(dumpPath, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(hy.data()), yCount * sizeof(__half));
    }

    double sumAbs = 0.0;
    for(size_t i = 0; i < yCount; ++i)
        sumAbs += std::abs(__half2float(hy[i]));

    std::cout << "{\"plan_ms\":" << planMs << ",\"exec_ms\":" << avgMs
              << ",\"ws_bytes\":" << wsSize << ",\"sum_abs\":" << sumAbs << "}\n";

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);
    if(dws)
        hipFree(dws);
    hipFree(dx);
    hipFree(dw);
    hipFree(dy);
    hipdnnDestroy(handle);
    hipStreamDestroy(stream);
    return 0;
}
