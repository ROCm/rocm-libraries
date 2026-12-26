/*! \file */
/* ************************************************************************
* Copyright (C) 2024-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "hipsparse_bench.hpp"
#include "utility.hpp"
#include <fstream>

// Return version.
std::string hipsparse_get_version()
{
    int  hipsparse_ver;
    char hipsparse_rev[256];

    hipsparseStatus_t status;

    hipsparseHandle_t handle;
    status = hipsparseCreate(&handle);
    if(HIPSPARSE_STATUS_SUCCESS != status)
    {
        throw_hipsparse_error("hipsparseCreate", status);
    }

    status = hipsparseGetVersion(handle, &hipsparse_ver);
    if(HIPSPARSE_STATUS_SUCCESS != status)
    {
        throw_hipsparse_error("hipsparseGetVersion", status);
    }

    status = hipsparseGetGitRevision(handle, hipsparse_rev);
    if(HIPSPARSE_STATUS_SUCCESS != status)
    {
        throw_hipsparse_error("hipsparseGetGitRevision", status);
    }

    status = hipsparseDestroy(handle);

    if(HIPSPARSE_STATUS_SUCCESS != status)
    {
        throw_hipsparse_error("hipsparseDestroy", status);
    }

    std::ostringstream os;
    os << hipsparse_ver / 100000 << "." << hipsparse_ver / 100 % 1000 << "." << hipsparse_ver % 100
       << "-" << hipsparse_rev;
    return os.str();
}

namespace
{
    void validate_matrix_file(const std::string& file)
    {
        if(file.empty() || file == "*")
            return;

        const auto path = resolve_matrix_path(file);
        if(path.extension() != ".bin" && path.extension() != ".mtx")
            throw std::invalid_argument("Invalid --file '" + file + "': expected .bin or .mtx");

        std::error_code ec;
        if(!fs::is_regular_file(path, ec) || !std::ifstream(path))
            throw std::invalid_argument("Cannot read --file '" + path.string() + "'");
    }
}

hipsparseStatus_t hipsparse_bench::preflight(int& argc, char**& argv)
{
    hipsparse_arguments_config args;
    options_description        desc("hipsparse client command line options");
    args.set_description(desc);
    help_requested = args.parse(argc, argv, desc) == -2;
    config         = args;
    if(help_requested)
        return HIPSPARSE_STATUS_SUCCESS;

    validate_matrix_file(args.filename);
    routine(args.function_name.c_str());
    device_id = args.device_id;
    return routine.dispatch(config, hipsparse_routine::dispatch_mode::preflight);
}

void hipsparse_bench::print_help_if_requested() const
{
    if(help_requested)
    {
        hipsparse_arguments_config::print_help(config.function);
        exit(0);
    }
}

hipsparseStatus_t hipsparse_bench::check_backend() const
{
    return routine.check_backend(config);
}

void hipsparse_bench::select_device() const
{
    if(hipSetDevice(device_id) != hipSuccess)
        throw std::runtime_error("hipsparse_bench error: cannot set device ID "
                                 + std::to_string(device_id));
}

hipsparseStatus_t hipsparse_bench::run() const
{
    return routine.dispatch(config, hipsparse_routine::dispatch_mode::run);
}

int hipsparse_bench::get_device_id() const
{
    return device_id;
}

// This is used for backward compatibility.
void hipsparse_bench::info_devices(std::ostream& out_) const
{
    int devs;
    if(hipGetDeviceCount(&devs) != hipSuccess)
    {
        std::cerr << "hipsparse_bench error: cannot get device count" << std::endl;
        exit(1);
    }

    std::cout << "Query device success: there are " << devs << " devices" << std::endl;
    for(int i = 0; i < devs; ++i)
    {
        hipDeviceProp_t prop{};
        if(hipGetDeviceProperties(&prop, i) != hipSuccess)
        {
            std::cerr << "hipsparse_bench error: cannot get device properties" << std::endl;
            exit(1);
        }

        out_ << "Device ID " << i << ": " << prop.name << std::endl;

        gpu_config g(prop);
        g.print(out_);
    }

    // Print header.
    {
        int             device_id = this->get_device_id();
        hipDeviceProp_t prop{};
        if(hipGetDeviceProperties(&prop, device_id) != hipSuccess)
        {
            std::cerr << "hipsparse_bench error: cannot get device properties" << std::endl;
            exit(1);
        }
        out_ << "Using device ID " << device_id << " (" << prop.name << ") for hipSPARSE"
             << std::endl
             << "-------------------------------------------------------------------------"
             << std::endl
             << "hipSPARSE version: " << hipsparse_get_version() << std::endl
             << std::endl;
    }
}
