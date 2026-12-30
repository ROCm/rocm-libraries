// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "benchmark_json.hpp"
#include "argument_model.hpp"
#include "hipblaslt_datatype2string.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace hipblaslt_bench
{
    namespace
    {
        std::string quotedString(std::string_view text)
        {
            static constexpr char hex[]  = "0123456789abcdef";
            std::string           result = "\"";
            for(unsigned char byte : text)
            {
                if(byte < 0x20)
                {
                    result += "\\u00";
                    result += hex[byte / 16];
                    result += hex[byte % 16];
                }
                else
                {
                    if(byte == '"' || byte == '\\')
                        result += '\\';
                    result += byte;
                }
            }
            return result + '"';
        }

        class Object
        {
        public:
            Object()
            {
                m_fields.imbue(std::locale::classic());
                m_fields << std::setprecision(std::numeric_limits<double>::max_digits10);
            }

            template <typename Value>
            void add(std::string_view name, const Value& value)
            {
                field(name);
                write(value);
            }

            template <typename Iterator>
            void array(std::string_view name, Iterator first, Iterator last)
            {
                field(name);
                m_fields << '[';
                for(auto item = first; item != last; ++item)
                {
                    if(item != first)
                        m_fields << ',';
                    write(*item);
                }
                m_fields << ']';
            }

            void object(std::string_view name, const std::string& json)
            {
                field(name);
                m_fields << (json.empty() ? "null" : json);
            }

            std::string str() const
            {
                return '{' + m_fields.str() + '}';
            }

        private:
            void field(std::string_view name)
            {
                if(m_fields.tellp() > 0)
                    m_fields << ',';
                m_fields << quotedString(name) << ':';
            }

            template <typename Value>
            void write(const Value& value)
            {
                if constexpr(std::is_floating_point_v<Value>)
                {
                    if(std::isfinite(value))
                        m_fields << value;
                    else
                        m_fields << "null";
                }
                else if constexpr(std::is_integral_v<Value>)
                    m_fields << +value;
                else
                    m_fields << quotedString(value);
            }

            std::ostringstream m_fields;
        };

        std::string problem(const Arguments& arg)
        {
            Object fields;
            auto   dimension = [&](const char* name, const int64_t* values) {
                if(arg.grouped_gemm > 1)
                    fields.array(name, values, values + arg.grouped_gemm);
                else
                    fields.add(name, values[0]);
            };
            fields.add("function", arg.function);
            fields.add("transA", std::string(1, arg.transA));
            fields.add("transB", std::string(1, arg.transB));
            fields.add("grouped_gemm", arg.grouped_gemm);
            fields.add("batch_count", arg.batch_count);
            fields.add("batch_mode", arg.batch_mode);
            dimension("m", arg.M);
            dimension("n", arg.N);
            dimension("k", arg.K);
            dimension("lda", arg.lda);
            dimension("ldb", arg.ldb);
            dimension("ldc", arg.ldc);
            dimension("ldd", arg.ldd);
            dimension("stride_a", arg.stride_a);
            dimension("stride_b", arg.stride_b);
            dimension("stride_c", arg.stride_c);
            dimension("stride_d", arg.stride_d);
            fields.add("alpha", arg.alpha);
            fields.add("beta", arg.beta);
            fields.add("scaleAlpha_vector", arg.scaleAlpha_vector);
            fields.add("device_scalar_alpha", arg.device_scalar_alpha);
            fields.add("a_type", hip_datatype_to_string(arg.a_type));
            fields.add("b_type", hip_datatype_to_string(arg.b_type));
            fields.add("c_type", hip_datatype_to_string(arg.c_type));
            fields.add("d_type", hip_datatype_to_string(arg.d_type));
            fields.add("compute_type", hipblas_computetype_to_string(arg.compute_type));
            fields.add("scaleA", static_cast<int>(arg.scaleA));
            fields.add("scaleB", static_cast<int>(arg.scaleB));
            fields.add("scaleC", arg.scaleC);
            fields.add("scaleD", arg.scaleD);
            fields.add("amaxD", arg.amaxD);
            fields.add("swizzle_a", arg.swizzle_a);
            fields.add("swizzle_b", arg.swizzle_b);
            fields.add("activation_type", hipblaslt_activation_type_to_string(arg.activation_type));
            fields.add("bias_vector", arg.bias_vector);
            fields.add("bias_source", hipblaslt_bias_source_to_string(arg.bias_source));
            fields.add("bias_type", hip_datatype_to_string(arg.bias_type));
            fields.add("use_e", arg.use_e);
            fields.add("gradient", arg.gradient);
            fields.add("aux_type", hip_datatype_to_string(arg.aux_type));
            fields.add("c_equal_d", arg.c_equal_d);
            fields.add("uniform_summation_order", arg.uniform_summation_order);
            fields.add("workspace", arg.user_allocated_workspace);
            fields.add("rotating_buffer", arg.rotating);
            fields.add("flush", arg.flush);
            fields.add("icache_rotate", hipblaslt_bench_options::icache_rotate());
            return fields.str();
        }

        std::string tuningFields(const Arguments& arg, const MeasuredSolution* applied = nullptr)
        {
            Object fields;
            auto   add = [&](const char* name, const auto& requested, auto member) {
                if(applied)
                    fields.add(name, applied->*member);
                else
                    fields.array(name,
                                 std::begin(requested),
                                 std::find(std::begin(requested), std::end(requested), -1));
            };
            add("splitk", arg.gsu_vector, &MeasuredSolution::splitK);
            add("wgm", arg.wgm_vector, &MeasuredSolution::wgm);
            return fields.str();
        }

        std::string identity(const MeasuredSolution& solution)
        {
            std::vector<std::string> names;
            std::string::size_type   start = 0;
            while(start < solution.launchNames.size())
            {
                auto end = solution.launchNames.find("; ", start);
                names.push_back(solution.launchNames.substr(start, end - start));
                if(end == std::string::npos)
                    break;
                start = end + 2;
            }
            Object fields;
            fields.add("index", solution.index);
            fields.add("uid", ArgumentLogging::format_solution_uid(solution.uid));
            fields.add("name", solution.name);
            fields.add("kernel_name", solution.kernelName);
            fields.array("kernel_names", names.begin(), names.end());
            return fields.str();
        }

        std::string timingFields(const Arguments& arg, const MeasuredSolution& solution)
        {
            const auto& timing = solution.timing;
            Object      fields;
            fields.add("us", timing.median_us);
            fields.add("iters", timing.hot_iters);
            fields.add("cold_iters", solution.coldIters);
            fields.add("use_gpu_timer", arg.use_gpu_timer);
            const auto rate = rate_per_second(
                solution.gflops * arg.batch_count, timing.median_us, ArgumentLogging::NA_value);
            fields.add("gflops", rate);
            fields.add(
                "gbps",
                rate_per_second(solution.gbytes, timing.median_us, ArgumentLogging::NA_value));
            if(timing.adaptive)
            {
                fields.add("batch", timing.batch);
                fields.add("samples", timing.samples);
                fields.add("mean_us", timing.mean_us);
                fields.add("min_us", timing.min_us);
                fields.add("cv", timing.cv);
                fields.add("rel_iqr", timing.rel_iqr);
                fields.add("status", ArgumentLogging::timing_status(timing));
            }
            ArgumentLogging::visit_metrics(
                arg, rate, [&](const auto& name, double value) { fields.add(name, value); });
            return fields.str();
        }

        std::string validation(const Arguments&        arg,
                               const MeasuredSolution& solution,
                               const Validation&       checks)
        {
            Object fields;
            if(arg.norm_check || arg.allclose_check || arg.ulp_check)
            {
                fields.add("cpu_us", checks.cpuUs);
                fields.add("cpu_gflops",
                           rate_per_second(solution.gflops * arg.batch_count,
                                           checks.cpuUs,
                                           ArgumentLogging::NA_value));
            }
            if(arg.norm_check)
                fields.add("norm_error", checks.norm);
            if(arg.allclose_check)
            {
                fields.add("atol", checks.atol);
                fields.add("rtol", checks.rtol);
            }
            if(arg.ulp_check)
            {
                fields.add("max_ulp_error", checks.maxUlp);
                fields.add("avg_ulp_error", checks.avgUlp);
            }
            if(checks.relaunchesMatch)
                fields.add("relaunches_match", *checks.relaunchesMatch);
            if(checks.uniform.status != UniformCheckResult::Status::off)
            {
                const bool col = arg.uniform_check == hipblaslt_uniform_check::column;
                fields.add(col ? "col_uniform" : "row_uniform", checks.uniform.status_name());
                fields.add(col ? "col_uniform_bad_rows" : "row_uniform_bad_cols",
                           checks.uniform.bad);
                fields.add(col ? "col_uniform_first_col" : "row_uniform_first_row",
                           checks.uniform.first);
            }
            fields.add("failures", checks.failures);
            return fields.str();
        }

        // The statuses that count as isAlgoSupported declining a solution or tuning.
        bool isSupportRefusal(const std::optional<hipblasStatus_t>& status)
        {
            return status == HIPBLAS_STATUS_INVALID_VALUE || status == HIPBLAS_STATUS_NOT_SUPPORTED;
        }
    }

    void JsonOutput::begin(const Arguments& arg, const hipDeviceProp_t& device)
    {
        m_reported   = false;
        m_dropFailed = false;
        m_reason.clear();
        m_status.reset();
        m_problem = problem(arg);
        Object hardware;
        hardware.add("name", device.name);
        hardware.add("gcnArchName", device.gcnArchName);
        hardware.add("CUs", device.multiProcessorCount);
        m_device    = hardware.str();
        m_requested = tuningFields(arg);
    }

    void JsonOutput::measured(const Arguments&        arg,
                              const MeasuredSolution& solution,
                              const Validation&       checks)
    {
        Object row;
        row.add("schema", "hipblaslt-bench/1");
        row.add("status", checks.failures ? "error" : "ok");
        row.add("message", checks.failures ? "verification failed" : "");
        row.add("hipblas_status", hipblas_status_to_string(HIPBLAS_STATUS_SUCCESS));
        row.object("problem", problem(arg));
        row.object("device", m_device);
        row.object("solution", identity(solution));
        row.object("requested", m_requested);
        row.object("applied", tuningFields(arg, &solution));
        row.object("timing", timingFields(arg, solution));
        row.object("validation", validation(arg, solution, checks));
        m_output << row.str() << std::endl;
        m_reported = true;
    }

    void JsonOutput::rejectedTuning(const Arguments&               arg,
                                    const std::string&             message,
                                    std::optional<hipblasStatus_t> status)
    {
        m_problem = problem(arg);
        // finish classifies the search by the status kept here. A drop that is
        // not a support refusal makes the search an error, so a refusal never
        // replaces it.
        const bool refusal = isSupportRefusal(status);
        if(m_dropFailed && refusal)
            return;
        m_dropFailed = !refusal;
        m_reason     = message;
        m_status     = status;
    }

    void JsonOutput::error(const std::string& message, std::optional<hipblasStatus_t> status)
    {
        writeFailure("error", message, status);
    }

    void JsonOutput::writeFailure(const char*                    outcome,
                                  const std::string&             message,
                                  std::optional<hipblasStatus_t> status)
    {
        Object row;
        row.add("schema", "hipblaslt-bench/1");
        row.add("status", outcome);
        row.add("message", message);
        if(status)
            row.add("hipblas_status", hipblas_status_to_string(*status));
        else
            row.object("hipblas_status", {});
        row.object("problem", m_problem);
        row.object("device", m_device);
        row.object("requested", m_requested);
        m_output << row.str() << std::endl;
        m_reported = true;
    }

    void JsonOutput::finish()
    {
        if(!m_reported)
            writeFailure(isSupportRefusal(m_status) ? "rejected" : "error",
                         m_reason.empty() ? "no solution was measured" : m_reason,
                         m_status);
        if(!m_output)
            throw std::runtime_error("Failed to write benchmark JSON output");
    }
}
