#include "hipconv/plugin_api.hpp"
#include "hipconv/hipconv.hpp"
#include "registry.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

namespace
{

thread_local std::string last_error;
thread_local const char* last_error_text = "";

// Record the thread's last error; a failure to copy `what` leaves a fixed message.
void set_error(const char* what) noexcept
{
    try
    {
        last_error      = what;
        last_error_text = last_error.c_str();
    }
    catch(...)
    {
        last_error_text = "out of memory while recording an error";
    }
}

// Run `body`, turning an exception into a status and the thread's last error.
//
// Every function in plugin_api.hpp that can fail runs through guarded, so no exception leaves the
// plugin.
template <typename Body>
hipconv_plugin_status_t guarded(Body&& body) noexcept
{
    try
    {
        last_error_text = "";
        body();
        return HIPCONV_PLUGIN_SUCCESS;
    }
    catch(const std::invalid_argument& e)
    {
        set_error(e.what());
        return HIPCONV_PLUGIN_INVALID_ARGUMENT;
    }
    catch(const std::exception& e)
    {
        set_error(e.what());
        return HIPCONV_PLUGIN_INTERNAL_ERROR;
    }
    catch(...)
    {
        set_error("unknown exception");
        return HIPCONV_PLUGIN_INTERNAL_ERROR;
    }
}

// Record hipconv::last_error_message() as the thread's last error when a launch or prepare call
// returned a HIP error.
void record_hip_status(hipError_t status) noexcept
{
    if(status != hipSuccess)
        set_error(hipconv::last_error_message());
}

void require(const void* pointer, const char* what)
{
    // append, since a std::operator+ instantiation would be exported with default visibility.
    if(pointer == nullptr)
        throw std::invalid_argument(std::string{what}.append(" is null"));
}

// Copy `text` to `buf`, null-terminated and truncated to `capacity` bytes.
void copy_text(const std::string& text, char* buf, size_t capacity)
{
    if(capacity == 0)
        return;
    require(buf, "buf");
    const size_t n = std::min(capacity - 1, text.size());
    std::memcpy(buf, text.data(), n);
    buf[n] = '\0';
}

} // namespace

// Catches most layout changes, though not a reordering or a new enum value.
static_assert(sizeof(hipconv::ConvParams) == 120 && sizeof(hipconv::Device) == 16 &&
                  sizeof(hipconv::Tolerance) == 12,
              "a type of the plugin API changed: bump HIPCONV_PLUGIN_API_VERSION and these sizes");

struct hipconv_plugin_plan
{
    hipconv::ConvLaunch launch;
};

extern "C"
{
    int hipconv_plugin_api_version(void) noexcept
    {
        return HIPCONV_PLUGIN_API_VERSION;
    }

    const char* hipconv_plugin_last_error(void) noexcept
    {
        return last_error_text;
    }

    // Returns "unknown", the value hipconv::config_version reports for a build with no version,
    // when the copy throws.
    const char* hipconv_plugin_config_version(void) noexcept
    {
        try
        {
            static const std::string version{hipconv::config_version()};
            return version.c_str();
        }
        catch(...)
        {
            return "unknown";
        }
    }

    hipconv_plugin_status_t
    hipconv_plugin_arch_names(const char** out, size_t capacity, size_t* count) noexcept
    {
        return guarded([&] {
            require(count, "count");
            if(capacity > 0)
                require(out, "out");
            // hipconv::arch_names views string literals, so each name is null-terminated.
            const auto names = hipconv::arch_names();
            for(size_t i = 0; i < std::min(capacity, names.size()); ++i)
                out[i] = names[i].data();
            *count = names.size();
        });
    }

    hipconv_plugin_status_t hipconv_plugin_resolve_arch(const char* name,
                                                        hipconv::ArchHandle* out) noexcept
    {
        return guarded([&] {
            require(name, "name");
            require(out, "out");
            *out = hipconv::resolve_arch(name).value_or(nullptr);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_has_device_code(int hip_device, bool* out) noexcept
    {
        return guarded([&] {
            require(out, "out");
            *out = hipconv::has_device_code(hip_device);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_unfold(const hipconv::ConvParams* par,
                                                  hipconv::ConvParams* out) noexcept
    {
        return guarded([&] {
            require(par, "par");
            require(out, "out");
            *out = par->unfolded();
        });
    }

    hipconv_plugin_status_t hipconv_plugin_get_valid_configs(const hipconv::Device* device,
                                                             const hipconv::ConvParams* par,
                                                             const hipconv::Algorithm* algorithm,
                                                             size_t max_ranked,
                                                             hipconv::ConvKernel** out,
                                                             size_t capacity,
                                                             size_t* count) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(count, "count");
            if(capacity > 0)
                require(out, "out");
            const auto kernels =
                algorithm != nullptr
                    ? hipconv::get_valid_configs(*device, *par, *algorithm, max_ranked)
                    : hipconv::get_valid_configs(*device, *par, max_ranked);
            std::copy_n(kernels.begin(), std::min(capacity, kernels.size()), out);
            *count = kernels.size();
        });
    }

    hipconv_plugin_status_t hipconv_plugin_find_config(const hipconv::Device* device,
                                                       const hipconv::ConvParams* par,
                                                       hipconv::ConvKernel** out) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(out, "out");
            *out = hipconv::find_config(*device, *par).value_or(nullptr);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_find_kernel(hipconv::ArchHandle arch,
                                                       const char* description,
                                                       hipconv::ConvKernel** out) noexcept
    {
        return guarded([&] {
            require(description, "description");
            require(out, "out");
            *out = hipconv::find_kernel(arch, description).value_or(nullptr);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_algorithm(hipconv::ConvKernel* kernel,
                                                     hipconv::Algorithm* out) noexcept
    {
        return guarded([&] {
            require(kernel, "kernel");
            require(out, "out");
            *out = hipconv::algorithm(kernel);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_matches_descriptor(hipconv::ConvKernel* kernel,
                                                              const char* spec,
                                                              bool* out,
                                                              char* error,
                                                              size_t capacity,
                                                              size_t* error_length) noexcept
    {
        return guarded([&] {
            require(kernel, "kernel");
            require(spec, "spec");
            require(out, "out");
            std::string message;
            *out = hipconv::matches_descriptor(kernel, spec, &message);
            if(*out)
                message.clear();
            copy_text(message, error, capacity);
            if(error_length != nullptr)
                *error_length = message.size();
        });
    }

    hipconv_plugin_status_t hipconv_plugin_is_applicable(hipconv::ConvKernel* kernel,
                                                         const hipconv::Device* device,
                                                         const hipconv::ConvParams* par,
                                                         bool* out) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(out, "out");
            *out = hipconv::is_applicable(kernel, *device, *par);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_is_deterministic(hipconv::ConvKernel* kernel,
                                                            const hipconv::Device* device,
                                                            const hipconv::ConvParams* par,
                                                            bool* out) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(out, "out");
            *out = hipconv::is_deterministic(kernel, *device, *par);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_get_predicted_time(hipconv::ConvKernel* kernel,
                                                              const hipconv::Device* device,
                                                              const hipconv::ConvParams* par,
                                                              float* out) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(out, "out");
            *out = hipconv::get_predicted_time(kernel, *device, *par);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_get_workspace_size(hipconv::ConvKernel* kernel,
                                                              const hipconv::Device* device,
                                                              const hipconv::ConvParams* par,
                                                              size_t* out) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(out, "out");
            *out = hipconv::get_workspace_size(kernel, *device, *par);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_get_tolerance(hipconv::ConvKernel* kernel,
                                                         const hipconv::Device* device,
                                                         const hipconv::ConvParams* par,
                                                         hipconv::Tolerance* out) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(out, "out");
            hipconv::get_tolerance(kernel, *device, *par, *out);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_get_reduction_shape(hipconv::ConvKernel* kernel,
                                                               const hipconv::Device* device,
                                                               const hipconv::ConvParams* par,
                                                               int* instruction_k,
                                                               size_t* chain,
                                                               size_t* partials) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(instruction_k, "instruction_k");
            require(chain, "chain");
            require(partials, "partials");
            const hipconv::ReductionShape shape =
                hipconv::get_reduction_shape(kernel, *device, *par);
            *instruction_k = shape.instruction_k;
            *chain         = shape.chain;
            *partials      = shape.partials;
        });
    }

    hipconv_plugin_status_t hipconv_plugin_describe(hipconv::ConvKernel* kernel,
                                                    hipconv_plugin_description_t what,
                                                    char* buf,
                                                    size_t capacity,
                                                    size_t* length) noexcept
    {
        return guarded([&] {
            require(kernel, "kernel");
            require(length, "length");
            const auto describe = [&]() -> std::string {
                switch(what)
                {
                case HIPCONV_PLUGIN_NAME:
                    return std::string{hipconv::name(kernel)};
                case HIPCONV_PLUGIN_CONFIG:
                    return hipconv::describe_config(kernel);
                case HIPCONV_PLUGIN_CONFIG_FULL:
                    return hipconv::describe_config(kernel, true);
                case HIPCONV_PLUGIN_KERNEL:
                    return hipconv::describe_kernel(kernel);
                }
                // A C caller can pass any int.
                throw std::invalid_argument("unknown description");
            };
            const std::string text = describe();
            copy_text(text, buf, capacity);
            *length = text.size();
        });
    }

    hipconv_plugin_status_t hipconv_plugin_launch(hipconv::ConvKernel* kernel,
                                                  const hipconv::Device* device,
                                                  const hipconv::ConvParams* par,
                                                  const void* in,
                                                  const void* wei,
                                                  void* out,
                                                  void* workspace,
                                                  hipStream_t stream,
                                                  hipError_t* hip_status) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(hip_status, "hip_status");
            *hip_status = hipconv::launch(kernel, *device, *par, in, wei, out, workspace, stream);
            record_hip_status(*hip_status);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_plan_create(hipconv::ConvKernel* kernel,
                                                       const hipconv::Device* device,
                                                       const hipconv::ConvParams* par,
                                                       hipconv_plugin_plan_t** out) noexcept
    {
        return guarded([&] {
            require(device, "device");
            require(par, "par");
            require(out, "out");
            *out      = nullptr;
            auto plan = hipconv::ConvLaunch::make(kernel, *device, *par);
            *out      = plan ? new hipconv_plugin_plan{std::move(*plan)} : nullptr;
        });
    }

    void hipconv_plugin_plan_destroy(hipconv_plugin_plan_t* plan) noexcept
    {
        delete plan;
    }

    hipconv_plugin_status_t hipconv_plugin_plan_workspace_size(const hipconv_plugin_plan_t* plan,
                                                               size_t* out) noexcept
    {
        return guarded([&] {
            require(plan, "plan");
            require(out, "out");
            *out = plan->launch.workspace_size();
        });
    }

    hipconv_plugin_status_t hipconv_plugin_plan_get_tolerance(const hipconv_plugin_plan_t* plan,
                                                              hipconv::Tolerance* out) noexcept
    {
        return guarded([&] {
            require(plan, "plan");
            require(out, "out");
            plan->launch.get_tolerance(*out);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_plan_prepare(const hipconv_plugin_plan_t* plan,
                                                        hipStream_t stream,
                                                        hipError_t* hip_status) noexcept
    {
        return guarded([&] {
            require(plan, "plan");
            require(hip_status, "hip_status");
            *hip_status = plan->launch.prepare(stream);
            record_hip_status(*hip_status);
        });
    }

    hipconv_plugin_status_t hipconv_plugin_plan_launch(const hipconv_plugin_plan_t* plan,
                                                       const void* in,
                                                       const void* wei,
                                                       void* out,
                                                       void* workspace,
                                                       hipStream_t stream,
                                                       hipError_t* hip_status) noexcept
    {
        return guarded([&] {
            require(plan, "plan");
            require(hip_status, "hip_status");
            *hip_status = plan->launch.launch(in, wei, out, workspace, stream);
            record_hip_status(*hip_status);
        });
    }

} // extern "C"
