// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Native in-process COMGR/HIP qualification for gfx950, without Python.
#include "../../runtime/gpu_test_device.hpp"
#include "rocke_runtime/kernel.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

void gemm_expr(rocke_ir_builder_t&);
void gemm_bias_relu(rocke_ir_builder_t&);
void energy_expr(rocke_ir_builder_t&);

namespace
{

rocke::KernelArtifact
    compile(const char* name, void (*fn)(rocke_ir_builder_t&), const std::string& arch)
{
    rocke_ir_builder_t b;
    if(rocke_ir_builder_init(&b, name) != ROCKE_OK)
        throw std::runtime_error("builder init failed");
    try
    {
        fn(b);
        auto a = rocke::compile_kernel(b.kernel, arch);
        rocke_ir_builder_free(&b);
        return a;
    }
    catch(...)
    {
        rocke_ir_builder_free(&b);
        throw;
    }
}

int number(int i, int seed)
{
    return ((i * 13 + i / 7 * 3 + seed) % 5) - 2;
}

void gemm_case(hipFunction_t fn, int m, int n, int k, bool bias_relu)
{
    const char* label = bias_relu ? "GEMM bias + ReLU" : "GEMM";
    const uint16_t half[] = {0xc000, 0xbc00, 0, 0x3c00, 0x4000};
    std::vector<uint16_t> a(m * k), b(k * n);
    for(int i = 0; i < m * k; ++i)
        a[i] = half[number(i, 1) + 2];
    for(int i = 0; i < k * n; ++i)
        b[i] = half[number(i, 4) + 2];
    std::vector<float> c(m * n, std::numeric_limits<float>::quiet_NaN());
    rocke::DeviceBuffer da(2 * a.size()), db(2 * b.size()), dc(4 * c.size());
    da.upload(a.data(), da.size());
    db.upload(b.data(), db.size());
    dc.upload(c.data(), dc.size());
    rocke::KernelArgs args;
    args.ptr(da.get()).ptr(db.get()).ptr(dc.get()).i32(n).i32(k);
    std::vector<float> bias;
    std::optional<rocke::DeviceBuffer> d_bias;
    if(bias_relu)
    {
        // Distinct on both sides of a 32-column tile; exact odd eighths of both signs.
        bias.resize(n);
        for(int j = 0; j < n; ++j)
            bias[j] = (2 * j + 1 - n) * 0.125f;
        d_bias.emplace(bias.size() * sizeof(float));
        d_bias->upload(bias.data(), d_bias->size());
        args.ptr(d_bias->get());
    }
    rocke::launch(fn, {unsigned(n / 32), unsigned(m / 32), 1}, {64, 1, 1}, args);
    rocke::synchronize();
    dc.download(c.data(), dc.size());
    std::size_t positive = 0;
    for(int i = 0; i < m; ++i)
        for(int j = 0; j < n; ++j)
        {
            int ref = 0;
            for(int l = 0; l < k; ++l)
                ref += number(i * k + l, 1) * number(l * n + j, 4);
            float expected = static_cast<float>(ref);
            if(bias_relu)
            {
                expected = std::max(0.0f, expected + bias[j]);
                positive += expected > 0;
            }
            if(c[i * n + j] != expected)
                throw std::runtime_error(std::string(label) + " mismatch at (" + std::to_string(i)
                                         + "," + std::to_string(j) + "): got "
                                         + std::to_string(c[i * n + j]) + ", expected "
                                         + std::to_string(expected));
        }
    if(bias_relu && (positive == 0 || positive == c.size()))
        throw std::runtime_error("GEMM fixture must exercise both ReLU branches");
    std::cout << "PASS " << label << " M,N,K=" << m << "," << n << "," << k << " all " << c.size()
              << " outputs exact\n";
}

void gemm(bool bias_relu, const std::string& arch)
{
    const char* name = bias_relu ? "gemm_bias_relu" : "gemm";
    auto artifact = compile(name, bias_relu ? gemm_bias_relu : gemm_expr, arch);
    rocke::Module mod(artifact.hsaco);
    auto fn = mod.function(name);
    gemm_case(fn, 32, 32, 16, bias_relu);
    gemm_case(fn, 64, 96, 80, bias_relu);
}

void energy(int rows, const std::string& arch)
{
    auto artifact = compile("energy", energy_expr, arch);
    rocke::Module mod(artifact.hsaco);
    std::vector<float> x(rows * 4), y(rows, std::numeric_limits<float>::quiet_NaN());
    for(int i = 0; i < rows * 4; ++i)
        x[i] = number(i, 3) * 0.25f;
    rocke::DeviceBuffer dx(4 * x.size()), dy(4 * y.size());
    dx.upload(x.data(), dx.size());
    dy.upload(y.data(), dy.size());
    rocke::KernelArgs args;
    args.ptr(dx.get()).ptr(dy.get());
    rocke::launch(mod.function("energy"), {unsigned(rows / 64), 1, 1}, {64, 1, 1}, args);
    rocke::synchronize();
    dy.download(y.data(), dy.size());
    for(int r = 0; r < rows; ++r)
    {
        float ref = 0;
        for(int l = 0; l < 4; ++l)
            ref += x[4 * r + l] * x[4 * r + l];
        if(y[r] != ref)
            throw std::runtime_error("reduction mismatch");
    }
    std::cout << "PASS energy rows=" << rows << " all outputs exact\n";
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        const bool required = argc == 2 && std::string(argv[1]) == "--require-device";
        if(argc != 1 && !required)
            throw std::invalid_argument("expected --require-device or no arguments");
        const auto device = rocke_test::gpu_device_or_skip({"gfx950"}, required);
        try
        {
            rocke::Compiler::compile("",
                                     rocke::Compiler::isa_for(device.target_id),
                                     {"-mllvm", "-unqualified-test-option"});
            throw std::runtime_error("unmeasured backend option was accepted");
        }
        catch(const std::invalid_argument& e)
        {
            if(std::string(e.what()).find("-unqualified-test-option") == std::string::npos)
                throw;
        }
        gemm(false, device.target_id);
        gemm(true, device.target_id);
        energy(64, device.target_id);
        energy(320, device.target_id);
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
