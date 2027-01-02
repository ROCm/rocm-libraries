#include "hipconv/hipconv.hpp"
#include "conv_kernel.h"
#include "device_runtime.h"
#include "algorithm.h"
#include "arch_registry.h"
#include "hip_util.h"
#include "launch_params.h"
#include "perf_model/predicted_time.h"
#include "registry.h"
#include "tolerance.h"

#ifdef HIPCONV_ENABLE_EXPLICIT_GEMM
#include "explicit_gemm/hipblaslt_matmul.hpp"
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipconv
{

// Address of the never-launched kernel in device_code_anchor.cpp, which has_device_code queries.
// This file compiles as C++, so it cannot define the kernel.
const void* device_code_anchor_address();

namespace
{

// Match an arch name against a bare gfx name, ignoring feature qualifiers
// (e.g. "gfx950:sramecc+:xnack-" matches "gfx950").
bool arch_name_matches(std::string_view requested, std::string_view registered)
{
    return requested.starts_with(registered) &&
           (requested.size() == registered.size() || requested[registered.size()] == ':');
}

// Drop the predicted times the merge ranked on; the public list carries none.
std::vector<ConvKernelHandle> handles(const std::vector<ScoredKernel>& scored)
{
    std::vector<ConvKernelHandle> out;
    out.reserve(scored.size());
    for(const auto& entry : scored)
        out.push_back(entry.kernel);
    return out;
}

// A selection or launch precondition; see hipconv.hpp.
void check_device(const Device& device)
{
    if(!device.arch)
        throw std::invalid_argument("null arch handle");
    if(device.cu_count <= 0 || device.cu_count > MAX_CU_COUNT)
        throw std::invalid_argument("device.cu_count must be in [1, MAX_CU_COUNT]");
}

// Whether every tensor of the layer has at most MAX_TENSOR_ELEMENTS elements.
bool within_size_limit(const ConvParams& par)
{
    // Reject groups <= 0; channels_per_group() would divide by zero.
    if(par.groups <= 0)
        return false;
    const auto fits = [](std::initializer_list<int> extents) {
        std::int64_t count = 1;
        for(const int x : extents)
            if(x > 0 && (__builtin_mul_overflow(count, x, &count) || count > MAX_TENSOR_ELEMENTS))
                return false;
        return true;
    };
    return fits({par.n, par.d, par.h, par.w, par.c}) &&
           fits({par.k, par.kd, par.kh, par.kw, par.channels_per_group()}) &&
           fits({par.n, par.e, par.p, par.q, par.k});
}

bool is_valid_layer(const ConvParams& par)
{
    return par.is_valid() && par.output_size_matches();
}

// Fast kernels are less accurate than direct convolution, so the caller opts in.
bool algorithm_enabled(Algorithm algo, const ConvParams& par)
{
    return algo != Algorithm::Fast || par.fast_conv_enabled;
}

// Throws for a layer get_valid_configs rejects as invalid.
void check_layer(const ConvParams& par)
{
    if(!is_valid_layer(par))
        throw std::invalid_argument("invalid ConvParams");
}

} // anonymous namespace

std::optional<ArchHandle> find_arch(std::string_view name)
{
    for(std::size_t i = 0; i < hipconv_arch_registry_size; ++i)
    {
        if(arch_name_matches(name, hipconv_arch_registry[i].name))
            return &hipconv_arch_registry[i];
    }
    return std::nullopt;
}

std::vector<std::string_view> arch_names()
{
    std::vector<std::string_view> names;
    names.reserve(hipconv_arch_registry_size);
    for(std::size_t i = 0; i < hipconv_arch_registry_size; ++i)
        names.push_back(hipconv_arch_registry[i].name);
    return names;
}

std::optional<ArchHandle> resolve_arch(std::string_view name)
{
    return find_arch(name);
}

bool has_device_code(int hip_device)
{
    enum : signed char
    {
        unknown = 0,
        present = 1,
        absent  = -1
    };
    static constexpr int max_cached_devices = 64;
    static std::array<std::atomic<signed char>, max_cached_devices> cache{};

    if(hip_device < 0)
        return false;
    const void* anchor = device_code_anchor_address();
    if(hip_device >= max_cached_devices)
    {
        const auto found = kernel_loads_on(anchor, hip_device);
        return found.has_value() && *found;
    }
    auto& slot = cache[static_cast<std::size_t>(hip_device)];
    if(const auto known = slot.load(std::memory_order_relaxed); known != unknown)
        return known == present;
    // A failed HIP call says nothing about the code object, so it is not cached.
    const auto found = kernel_loads_on(anchor, hip_device);
    if(!found.has_value())
        return false;
    signed char known = unknown;
    if(slot.compare_exchange_strong(known, *found ? present : absent, std::memory_order_relaxed))
        return *found;
    return known == present;
}

std::vector<ConvKernelHandle> get_valid_configs(const Device& device,
                                                const ConvParams& par,
                                                Algorithm algo,
                                                std::size_t max_ranked)
{
    check_device(device);
    if(!is_valid_layer(par) || !within_size_limit(par))
        return {};
    for(const auto& entry : device.arch->algorithms)
    {
        if(entry.algorithm == algo && algorithm_enabled(algo, par))
            return handles(entry.impl->get_valid_configs(device, par, max_ranked));
    }
    return {};
}

std::vector<ConvKernelHandle>
get_valid_configs(const Device& device, const ConvParams& par, std::size_t max_ranked)
{
    check_device(device);
    if(!is_valid_layer(par) || !within_size_limit(par))
        return {};
    // One prediction over every algorithm's configs computes the performance model's layer terms
    // once.
    std::vector<ScoredKernel> scored;
    for(const auto& entry : device.arch->algorithms)
        if(algorithm_enabled(entry.algorithm, par))
            entry.impl->append_valid_configs(device, par, scored);
    predict_configs(device, par, scored);
    keep_top_ranked(scored, max_ranked);
    return handles(scored);
}

std::optional<ConvKernelHandle> find_config(const Device& device, const ConvParams& par)
{
    auto cfgs = get_valid_configs(device, par);
    if(cfgs.empty())
        return std::nullopt;
    return cfgs.front();
}

namespace
{
// Applies get_valid_configs' filter to one kernel, for is_applicable and ConvLaunch::make.
bool kernel_supports(const ConvKernel* kernel, const Device& device, const ConvParams& par)
{
    const auto algorithm_supports = [&] {
        for(const auto& entry : device.arch->algorithms)
            if(entry.algorithm == kernel->algorithm())
                return algorithm_enabled(entry.algorithm, par) && entry.impl->is_applicable(par);
        return false;
    };
    return is_valid_layer(par) && within_size_limit(par) && algorithm_supports() &&
           kernel->supports_dims(par.dims) && kernel->is_applicable(device, par) &&
           kernel->is_valid_config(device, par);
}

void check_kernel(ConvKernelHandle kernel, const Device& device)
{
    if(!kernel)
        throw std::invalid_argument("null kernel");
    check_device(device);
}
} // namespace

bool is_applicable(ConvKernelHandle kernel, const Device& device, const ConvParams& par)
{
    check_kernel(kernel, device);
    return kernel_supports(kernel, device, par);
}

std::string_view name(ConvKernelHandle kernel)
{
    if(!kernel)
        throw std::invalid_argument("null kernel");
    return kernel->name();
}

Algorithm algorithm(ConvKernelHandle kernel)
{
    if(!kernel)
        throw std::invalid_argument("null kernel");
    return kernel->algorithm();
}

std::string describe_config(ConvKernelHandle kernel, bool full)
{
    if(!kernel)
        throw std::invalid_argument("null kernel");
    return kernel->describe_config(full);
}

std::string describe_kernel(ConvKernelHandle kernel)
{
    if(!kernel)
        throw std::invalid_argument("null kernel");
    std::string description(kernel->name());
    const std::string config = kernel->describe_config(true);
    if(!config.empty())
        description += "[" + config + "]";
    return description;
}

auto split_kernel_description(std::string_view desc)
    -> std::pair<std::string_view, std::string_view>
{
    char const* begin  = desc.data();
    char const* cursor = begin;
    char const* lim    = desc.data() + desc.size();

    while(cursor < lim && *cursor != '[' && *cursor != ']')
        ++cursor;
    if(cursor == lim)
        return {desc, ""};
    char const* lbr_pos = cursor;
    char const* rbr_pos = cursor + (lim - cursor - 1);
    if(lbr_pos > begin && *lbr_pos == '[' && *rbr_pos == ']' && rbr_pos - lbr_pos > 1)
        return {std::string_view{begin, lbr_pos}, std::string_view{lbr_pos + 1, rbr_pos}};

    return {"", ""};
}

std::optional<ConvKernelHandle> find_kernel(ArchHandle arch, std::string_view description)
{
    if(!arch)
        throw std::invalid_argument("null arch handle");
    const std::less<> before;
    if(before(arch, hipconv_arch_registry) ||
       !before(arch, hipconv_arch_registry + hipconv_arch_registry_size))
        throw std::invalid_argument("arch handle not from find_arch");

    const auto [family_name, config] = split_kernel_description(description);
    if(family_name.empty())
        return std::nullopt;

    const auto reprhash = RepresentationHashPair(config);
    for(const auto& entry : arch->algorithms)
    {
        for(const ConvKernelGroup* group : entry.impl->kernel_groups())
        {
            if(!group->kernels.empty() && group->kernels.front()->name() == family_name)
            {
                auto kernel = group->get_kernel_by_config(reprhash);
                if(kernel)
                    return kernel;
            }
        }
    }
    return std::nullopt;
}

bool matches_descriptor(ConvKernelHandle kernel, std::string_view spec, std::string* error)
{
    if(!kernel)
        throw std::invalid_argument("null kernel");
    return kernel->matches_descriptor(spec, error);
}

size_t get_workspace_size(ConvKernelHandle kernel, const Device& device, const ConvParams& par)
{
    check_kernel(kernel, device);
    check_layer(par);
    return kernel->get_workspace_size(device, par);
}

bool is_deterministic(ConvKernelHandle kernel, const Device& device, const ConvParams& par)
{
    check_kernel(kernel, device);
    check_layer(par);
    return kernel->is_deterministic(device, par);
}

float get_predicted_time(ConvKernelHandle kernel, const Device& device, const ConvParams& par)
{
    check_kernel(kernel, device);
    check_layer(par);
    return predicted_time(kernel, device, par);
}

namespace
{

thread_local std::string last_message;

// Record the message of a launch or prepare call that failed; "" if allocating it throws.
hipconvError_t failed(hipconvError_t code, const char* message) noexcept
{
    try
    {
        last_message = message;
    }
    catch(...)
    {
        last_message.clear();
    }
    return code;
}

} // namespace

const char* last_error_message() noexcept
{
    return last_message.c_str();
}

hipconvError_t launch(ConvKernelHandle kernel,
                      const Device& device,
                      const ConvParams& par,
                      const void* in,
                      const void* wei,
                      void* out,
                      void* workspace,
                      hipStream_t stream)
{
    last_message.clear();
    if(!kernel || !device.arch || device.cu_count <= 0 || device.cu_count > MAX_CU_COUNT ||
       !is_valid_layer(par) || !algorithm_enabled(kernel->algorithm(), par))
        return failed(hipErrorInvalidValue,
                      "hipconv::launch: invalid kernel, device or parameters, or an "
                      "Algorithm::Fast kernel with par.fast_conv_enabled false");
    // Internally hipconv throws on error; the public API translates that into
    // a return code. Execution faults are asynchronous and surface at a later
    // synchronization, not here.
    try
    {
        kernel->launch(
            kernel->get_launch_params(device, par), device, par, in, wei, out, workspace, stream);
    }
    catch(const HipError& e)
    {
        // Clear the failed HIP call's error, so that the next launch does not report it again.
        (void)hipGetLastError();
        return failed(e.code, e.what());
    }
    return hipSuccess;
}

void get_tolerance(ConvKernelHandle kernel,
                   const Device& device,
                   const ConvParams& par,
                   Tolerance& tol)
{
    check_kernel(kernel, device);
    check_layer(par);
    tol = kernel->publishes_tolerance()
              ? get_worst_case_tolerance(par, kernel->get_reduction_shape(device, par))
              : Tolerance{};
}

void get_tolerance(ConvKernelHandle kernel,
                   const Device& device,
                   const ConvParams& par,
                   float& atol,
                   float& rtol)
{
    Tolerance tol;
    get_tolerance(kernel, device, par, tol);
    atol = tol.atol;
    rtol = folded_rtol(tol);
}

ReductionShape
get_reduction_shape(ConvKernelHandle kernel, const Device& device, const ConvParams& par)
{
    check_kernel(kernel, device);
    return kernel->get_reduction_shape(device, par);
}

struct ConvLaunch::State
{
    ConvKernel* kernel;
    Device device;
    ConvParams par;
    LaunchParams lp;
    size_t workspace_size;
};

std::optional<ConvLaunch>
ConvLaunch::make(ConvKernelHandle kernel, const Device& device, ConvParams par)
{
    check_kernel(kernel, device);
    if(!kernel_supports(kernel, device, par))
        return std::nullopt;

    auto lp = kernel->get_launch_params(device, par);
    auto ws = kernel->get_workspace_size(device, par);
    auto st = std::make_unique<State>(State{kernel, device, std::move(par), lp, ws});
    return ConvLaunch{std::move(st)};
}

ConvLaunch::ConvLaunch(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}

ConvLaunch::ConvLaunch(ConvLaunch&&) noexcept            = default;
ConvLaunch& ConvLaunch::operator=(ConvLaunch&&) noexcept = default;
ConvLaunch::~ConvLaunch()                                = default;

size_t ConvLaunch::workspace_size() const noexcept
{
    return state_->workspace_size;
}

void ConvLaunch::get_tolerance(Tolerance& tol) const
{
    tol = state_->kernel->publishes_tolerance()
              ? get_worst_case_tolerance(
                    state_->par, state_->kernel->get_reduction_shape(state_->device, state_->par))
              : Tolerance{};
}

void ConvLaunch::get_tolerance(float& atol, float& rtol) const
{
    Tolerance tol;
    get_tolerance(tol);
    atol = tol.atol;
    rtol = folded_rtol(tol);
}

const Device& ConvLaunch::device() const noexcept
{
    return state_->device;
}

const ConvParams& ConvLaunch::params() const noexcept
{
    return state_->par;
}

ConvKernelHandle ConvLaunch::kernel() const noexcept
{
    return state_->kernel;
}

hipconvError_t ConvLaunch::prepare([[maybe_unused]] hipStream_t stream) const
{
    last_message.clear();
#ifdef HIPCONV_ENABLE_EXPLICIT_GEMM
    if(!state_->lp.gemm_plan)
        return hipSuccess;
    try
    {
        check_no_pending_error("prepare the launch");
        explicit_gemm::resolve_gemm(*state_->lp.gemm_plan, stream);
    }
    catch(const HipError& e)
    {
        // Clear the failed HIP call's error, so that the next launch does not report it again.
        (void)hipGetLastError();
        return failed(e.code, e.what());
    }
#endif
    return hipSuccess;
}

hipconvError_t ConvLaunch::launch(const void* in,
                                  const void* wei,
                                  void* out,
                                  void* workspace,
                                  hipStream_t stream) const
{
    last_message.clear();
    // Internally hipconv throws on error; the public API translates that into
    // a return code. Execution faults are asynchronous and surface at a later
    // synchronization, not here.
    try
    {
        state_->kernel->launch(
            state_->lp, state_->device, state_->par, in, wei, out, workspace, stream);
    }
    catch(const HipError& e)
    {
        // Clear the failed HIP call's error, so that the next launch does not report it again.
        (void)hipGetLastError();
        return failed(e.code, e.what());
    }
    return hipSuccess;
}

} // namespace hipconv
