/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022 Advanced Micro Devices, Inc.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include "argument_model.hpp"
#include "efficiency_monitor.hpp"

// FLOPS/CLOCK/CU values for gfx942
uint32_t hipblaslt_get_flops_per_clock_per_cu_gfx942(const hipDataType          inputType,
                                                     const hipblasComputeType_t computeType)
{
    if(inputType == HIP_R_32F || inputType == HIP_R_64F)
        return 256;
    else if(computeType == HIPBLAS_COMPUTE_32F_FAST_TF32)
        return 1024;
    else if(inputType == HIP_R_16F || inputType == HIP_R_16BF)
        return 2048;
    else if(inputType == HIP_R_8F_E4M3_FNUZ || inputType == HIP_R_8F_E5M2_FNUZ
            || inputType == HIP_R_8F_E4M3 || inputType == HIP_R_8F_E5M2 || inputType == HIP_R_8I)
        return 4096;
    else
        return 0;
}

// FLOPS/CLOCK/CU values for gfx950
uint32_t hipblaslt_get_flops_per_clock_per_cu_gfx950(const hipDataType          inputType,
                                                     const hipblasComputeType_t computeType)
{
    if(inputType == HIP_R_64F)
        return 128;
    else if(inputType == HIP_R_32F)
        return 256;
    else if(inputType == HIP_R_16F || inputType == HIP_R_16BF)
        return 4096;
    else if(inputType == HIP_R_8F_E4M3_FNUZ || inputType == HIP_R_8F_E5M2_FNUZ
            || inputType == HIP_R_8F_E4M3 || inputType == HIP_R_8F_E5M2 || inputType == HIP_R_8I)
        return 8192;
    else
        return 0;
}

// this should have been a member variable but due to the complex variadic template this singleton allows global control
static bool log_function_name{};

void ArgumentModel_set_log_function_name(bool f)
{
    log_function_name = f;
}

bool ArgumentModel_get_log_function_name()
{
    return log_function_name;
}

template <typename Emit>
static void visit_efficiency(const Arguments& arg, double hipblaslt_gflops, const Emit& emit)
{
    auto efficiency_monitor = EfficiencyMonitor::create();
    if(!efficiency_monitor->efficiencyReport())
        return;

    auto     device_string = efficiency_monitor->getDeviceString();
    uint32_t flops_per_clock_per_cu{};
    if(device_string == "gfx942")
        flops_per_clock_per_cu
            = hipblaslt_get_flops_per_clock_per_cu_gfx942(arg.a_type, arg.compute_type);
    else if(device_string == "gfx950")
        flops_per_clock_per_cu
            = hipblaslt_get_flops_per_clock_per_cu_gfx950(arg.a_type, arg.compute_type);

    if(flops_per_clock_per_cu != 0)
    {
        double theoretical_gflops = flops_per_clock_per_cu * efficiency_monitor->getCuCount()
                                    * efficiency_monitor->getLowestAverageSYSCLK() * 0.001;
        emit("efficiency", (hipblaslt_gflops / theoretical_gflops) * 100);
    }
}

template <typename Emit>
static void visit_performance(const Emit& emit)
{
    auto efficiency_monitor = EfficiencyMonitor::create();
    if(!efficiency_monitor->enabled())
        return;

    if(efficiency_monitor->efficiencyReport())
    {
        emit("num_cu", efficiency_monitor->getCUs());
        emit("tiles_per_cu", efficiency_monitor->getTilesPerCuValue());
        emit("tile0_gran", efficiency_monitor->getTile0Granularity());
        emit("tile1_gran", efficiency_monitor->getTile1Granularity());
        emit("cu_gran", efficiency_monitor->getCuGranularity());
        emit("wave_gran", efficiency_monitor->getWaveGranularity());
        emit("total_gran", efficiency_monitor->getTotalGranularityValue());
        emit("mem_read_bytes", efficiency_monitor->getMemReadBytes());
        emit("mem_write_bytes", efficiency_monitor->getMemWriteBytesD());
    }

    if(!efficiency_monitor->detailedReport())
    {
        emit("lowest_avg_freq", efficiency_monitor->getLowestAverageSYSCLK());
        emit("lowest_median_freq", efficiency_monitor->getLowestMedianSYSCLK());
    }
    else
    {
        auto allAvgSYSCLK = efficiency_monitor->getAllAverageSYSCLK();
        for(size_t index = 0; index < allAvgSYSCLK.size(); ++index)
            emit("avg_freq" + std::to_string(index), allAvgSYSCLK[index]);

        auto allMedianSYSCLK = efficiency_monitor->getAllMedianSYSCLK();
        for(size_t index = 0; index < allMedianSYSCLK.size(); ++index)
            emit("median_freq" + std::to_string(index), allMedianSYSCLK[index]);
    }

    emit("avg_MCLK", efficiency_monitor->getAverageMEMCLK());
    emit("median_MCLK", efficiency_monitor->getMedianMEMCLK());
}

static auto metric_columns(hipblaslt_internal_ostream& names, hipblaslt_internal_ostream& values)
{
    return [&](const std::string& name, auto value) {
        names << "," << name;
        values << "," << value;
    };
}

void ArgumentModel_log_performance(hipblaslt_internal_ostream& names,
                                   hipblaslt_internal_ostream& values)
{
    visit_performance(metric_columns(names, values));
}

void ArgumentModel_log_efficiency(hipblaslt_internal_ostream& names,
                                  hipblaslt_internal_ostream& values,
                                  const Arguments&            arg,
                                  double                      gflops)
{
    visit_efficiency(arg, gflops, metric_columns(names, values));
}

void ArgumentLogging::visit_metrics(const Arguments&                                       arg,
                                    double                                                 gflops,
                                    const std::function<void(const std::string&, double)>& emit)
{
    visit_performance(emit);
    visit_efficiency(arg, gflops, emit);
}
