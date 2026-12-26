#pragma once

#include "dispatch_key.h"
#include "hipconv/device.hpp"
#include "hipconv/predicted_time.hpp"
#include "internal_api.h"
#include "kv_descriptor.h"
#include "tolerance.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct LaunchParams;

typedef struct ihipStream_t* hipStream_t;

namespace hipconv::perf_model
{
struct ConfigInputs;
}

namespace hipconv
{

class ConvKernel;

class RepresentationHashPair
{
public:
    RepresentationHashPair(std::string_view repr);
    inline auto repr() const { return repr_; }
    inline auto hash() const { return hash_; }

private:
    std::string_view repr_;
    std::uint32_t hash_;
};

// A non-owning view over a contiguous array of ConvKernel pointers and a pointer to a function that
// looks up kernels by a string representation of its config. Each kernel TU exposes its kernels[]
// this way so per-arch backends can iterate kernels uniformly without templating on each TU's
// count.
struct ConvKernelGroup
{
    // Every member is required: dispatch needs kernels_by_key, key_slots and key_for.
    constexpr ConvKernelGroup(std::span<ConvKernel* const> kernels_,
                              ConvKernel* (*get_kernel_by_config_)(RepresentationHashPair const&),
                              std::span<ConvKernel* const> kernels_by_key_,
                              std::span<const KeySlot> key_slots_,
                              std::uint32_t (*key_for_)(const hipconv::ConvParams&))
        : kernels(kernels_)
        , get_kernel_by_config(get_kernel_by_config_)
        , kernels_by_key(kernels_by_key_)
        , key_slots(key_slots_)
        , key_for(key_for_)
    {
    }

    std::span<ConvKernel* const> kernels;
    ConvKernel* (*get_kernel_by_config)(RepresentationHashPair const& cfg);
    // The kernels sorted by (dispatch key, table position), and the table of slots that locates
    // each key's run in that order.
    std::span<ConvKernel* const> kernels_by_key;
    std::span<const KeySlot> key_slots;
    // The hash of the family's key_for(par).
    //
    // get_valid_configs calls is_valid_config only on the kernels with this key. See
    // docs/config-ranking.md, "One loop builds the queue".
    std::uint32_t (*key_for)(const hipconv::ConvParams& par);

    // The kernels whose dispatch key is the layer's, in table order.
    std::span<ConvKernel* const> kernels_for(const hipconv::ConvParams& par) const
    {
        const KeyRun run = find_key(key_slots, key_for(par));
        return kernels_by_key.subspan(run.first, run.count);
    }
};

// One kernel and the time predicted for it on a layer.
struct ScoredKernel
{
    ConvKernel* kernel;
    float predicted_ms;
    // Set by predict_configs on an untrained config whose family ranks it above the trained ones.
    bool above_trained = false;
    // Set by predict_configs on a config its family ranks after every predicted one.
    bool below_trained = false;
};

// Order the scored kernels fastest first, and drop all but `max_ranked` of them.
//
// Kernels marked `above_trained` rank first, then predicted kernels by time, then those marked
// `below_trained`, then those without a prediction.
// Stable, so table order wins a tie and orders each group of kernels without a prediction.
// Ranking and truncation are the same operation at every level, an algorithm over its spans and
// the registry over its algorithms, so every level takes the caller's limit.
//
// min-heap or partial_sort would not be a stable alternative and would not be significantly
// faster for a small number of kernels.
inline void keep_top_ranked(std::vector<ScoredKernel>& scored, std::size_t max_ranked)
{
    std::stable_sort(
        scored.begin(), scored.end(), [](const ScoredKernel& a, const ScoredKernel& b) {
        const auto tier = [](const ScoredKernel& s) {
            return s.above_trained                       ? 0
                   : !has_predicted_time(s.predicted_ms) ? 3
                   : s.below_trained                     ? 2
                                                         : 1;
        };
        const int ta = tier(a);
        const int tb = tier(b);
        return ta < tb || (ta == 1 && tb == 1 && a.predicted_ms < b.predicted_ms);
    });
    if(scored.size() > max_ranked)
        scored.resize(max_ranked);
}

// The work one pass of a launch does: one kernel, or one memset or library call.
//
// Byte counts are the global memory traffic the pass issues, before any cache reuse.
struct PassCost
{
    std::string_view kind; // "conv", "reduce", "memset", "gemm", ...
    // Workgroups launched; 0 where a library chooses the grid.
    std::uint32_t grid  = 0;
    std::uint32_t block = 0;
    // Work units the grid runs, which a persistent grid walks in rounds; grid otherwise.
    std::uint64_t tasks = 0;
    // Waves resident on each SIMD: the lesser of the VGPR and LDS limit and what the grid
    // supplies; 0 where unknown.
    std::uint32_t waves_per_simd = 0;
    // FLOPs of the pass's matrix instructions.
    // A tf32 multiply counts as the three bf16 products that implement it.
    double matrix_flops = 0;
    // SIMD cycles spent issuing the pass's matrix instructions, summed over the grid.
    double matrix_cycles = 0;
    double other_flops   = 0;
    // Bytes requested by in-bounds loads; an out-of-range buffer load requests none.
    double bytes_read    = 0;
    double bytes_written = 0;
    double atomic_bytes  = 0;
};

// The passes of one launch, in issue order.
struct LaunchCost
{
    static constexpr int MAX_PASSES = 4;
    PassCost pass[MAX_PASSES];
    int passes = 0;

    // Aborts in every build type, so a family that adds a pass without raising MAX_PASSES fails
    // at its first ranking.
    void add(const PassCost& p)
    {
        if(passes == MAX_PASSES)
            std::abort();
        pass[passes++] = p;
    }
};

// The host handles of the kernels one launch runs, as `&kernel<...>` has them in host code: the
// main kernel, the reduction that follows it where a launch has one, and another kernel the launch
// runs, such as stem_wgrad's tail or cook_toom_f43's weight transform. A handle is what
// find_kernel_resources keys on; nullptr stands for a kernel that the launch does not run or whose
// resources a family does not report.
struct KernelHandles
{
    const void* main   = nullptr;
    const void* reduce = nullptr;
    const void* tail   = nullptr;
};

// The host handle of `kernel`, a `__global__` function: the value `&kernel` has in host code, which
// `<<<>>>` and hipLaunchKernel take and find_kernel_resources keys on.
template <class Kernel>
const void* kernel_handle(Kernel* kernel)
{
    return reinterpret_cast<const void*>(kernel);
}

// The handles of the kernels a launch of one config runs on `par`. A family defines it as
// `template <Config cfg> KernelHandles kernel_handles(const Device&, const ConvParams&)` beside
// launch_impl<cfg>, choosing the same kernels that launch_impl<cfg> launches.
using KernelHandlesFn = KernelHandles (*)(const hipconv::Device&, const hipconv::ConvParams&);

class HIPCONV_INTERNAL_API ConvKernel
{
public:
    using LaunchFn = void (*)(const LaunchParams&,
                              const hipconv::Device&,
                              const hipconv::ConvParams&,
                              const void*,
                              const void*,
                              void*,
                              void*,
                              hipStream_t);

    constexpr explicit ConvKernel(LaunchFn launch_fn) : launch_fn_(launch_fn) {}

    constexpr ConvKernel(const ConvKernel&)  = default;
    ConvKernel& operator=(const ConvKernel&) = delete;

    virtual ~ConvKernel() = default;

    // Short kernel-family name (e.g. "direct_l1", "direct").
    //
    // Used to select a family by name (the app's --variant filter) and to label
    // rows in listings. Kernels in the same family share one name. A family class also defines
    // it as the constant FAMILY, which perf_model::<arch>::CONFIG_INPUTS reads at compile time.
    virtual std::string_view name() const = 0;

    // The algorithm this kernel's family belongs to. Set by the family base.
    virtual hipconv::Algorithm algorithm() const = 0;

    // The kernel's configuration as key=value fields; empty for a family without any.
    //
    // describe_config and matches_descriptor are built on it.
    virtual KVDescriptor config_descriptor() const { return {}; }

    // Return a specification of the kernel's configuration.
    //
    // The spec string is a comma-separated list of key=value pairs. `full` renders
    // every field; otherwise default values are omitted. No default argument: on a
    // virtual it would bind statically.
    virtual std::string describe_config(bool full) const
    {
        return config_descriptor().describe(full);
    }

    // Does this kernel's configuration satisfy the given spec?
    //
    // True if the configuration matches every key-value pair in the spec.
    // Set *error and return false on bad syntax or an unknown key.
    virtual bool matches_descriptor(std::string_view spec, std::string* error) const;

    // Does this kernel family support the given parameters?
    //
    // Must not read cfg_: the dispatcher asks the first kernel in a span and takes the answer
    // for the whole span.
    virtual bool is_applicable(const hipconv::Device& dev,
                               const hipconv::ConvParams& par) const = 0;

    // Does this kernel family support the given number of dimensions?
    //
    // Two-dimensional unless a family overrides this; direct_l1 does, for conv3d.
    // Same span contract as is_applicable, which is why the answer must not depend
    // on the config: a family serving both dimensionalities answers for both and
    // lets is_valid_config pick the config.
    virtual bool supports_dims(int dims) const { return dims == 2; }

    // Does this specific kernel configuration support the given parameters?
    virtual bool is_valid_config(const hipconv::Device& dev,
                                 const hipconv::ConvParams& par) const = 0;

    // Append the valid configs among `candidates` to `valid`, in order, without predicted times.
    //
    // get_valid_configs sets each one's predicted time afterwards. It calls this
    // on the first kernel of a span, passing the span's kernels of the layer's key. Like
    // is_applicable, it must not read its own cfg_. A family overrides it to derive what its
    // is_valid_config needs from the layer once for all of them.
    virtual void append_valid_configs(const hipconv::Device& dev,
                                      const hipconv::ConvParams& par,
                                      std::span<ConvKernel* const> candidates,
                                      std::vector<ScoredKernel>& valid) const
    {
        for(ConvKernel* kernel : candidates)
            if(kernel->is_valid_config(dev, par))
                valid.push_back({kernel, PREDICTED_TIME_UNAVAILABLE});
    }

    virtual LaunchParams get_launch_params(const hipconv::Device& dev,
                                           const hipconv::ConvParams& par) const = 0;

    // Enqueue the kernel; throw on a launch-time failure.
    //
    // Defined out-of-line in conv_kernel.cpp so this header stays free of HIP
    // headers, since every kernel translation unit includes it.
    void launch(const LaunchParams& lp,
                const hipconv::Device& dev,
                const hipconv::ConvParams& par,
                const void* in,
                const void* wei,
                void* out,
                void* workspace,
                hipStream_t stream) const;

    virtual size_t get_workspace_size(const hipconv::Device& /*dev*/,
                                      const hipconv::ConvParams& /*par*/) const
    {
        return 0;
    }

    // Whether two launches on the same inputs write bitwise-identical outputs.
    //
    // A family whose workgroups add into one output element atomically overrides this.
    virtual bool is_deterministic(const hipconv::Device& /*dev*/,
                                  const hipconv::ConvParams& /*par*/) const
    {
        return true;
    }

    // Whether a config of a family the arch's model was not trained on ranks above the layer's
    // trained configs.
    //
    // True for a family measured faster than every trained family on the layer; see
    // docs/config-ranking.md.
    virtual bool ranks_above_trained(const hipconv::Device& /*dev*/,
                                     const hipconv::ConvParams& /*par*/) const
    {
        return false;
    }

    // Whether a config ranks after every other config with a predicted time, in table order, as
    // a fallback that covers layers the family's tuned configs do not.
    virtual bool ranks_below_trained(const hipconv::Device& /*dev*/,
                                     const hipconv::ConvParams& /*par*/) const
    {
        return false;
    }

    // The passes a launch on `par` runs and the work of each; no passes for a family that does
    // not describe its launch yet. Queried only on a valid config.
    virtual LaunchCost get_launch_cost(const hipconv::Device& /*dev*/,
                                       const hipconv::ConvParams& /*par*/) const
    {
        return {};
    }

    // Set by the generated kernel table of a family that defines kernel_handles.
    constexpr void set_kernel_handles(KernelHandlesFn kernel_handles)
    {
        kernel_handles_ = kernel_handles;
    }

    // The handles of the kernels a launch on `par` runs on `dev`; none for a family without
    // kernel_handles.
    KernelHandles launched_kernels(const hipconv::Device& dev, const hipconv::ConvParams& par) const
    {
        return kernel_handles_ ? kernel_handles_(dev, par) : KernelHandles{};
    }

    // How this kernel reduces each result element on `par`. A family whose matrix instructions
    // and partial sums round fewer times than recursive summation overrides this.
    virtual hipconv::ReductionShape get_reduction_shape(const hipconv::Device& /*dev*/,
                                                        const hipconv::ConvParams& par) const
    {
        return hipconv::get_default_reduction_shape(par);
    }

    // The performance model's inputs that depend on this config alone (perf_model/config_inputs.h);
    // null for a config of a family the model does not rank.
    const perf_model::ConfigInputs* model_inputs() const { return model_inputs_; }

    // Set by the generated kernel table, or by the constructor of an explicit-GEMM kernel, which
    // has no generated table.
    constexpr void set_model_inputs(const perf_model::ConfigInputs* inputs)
    {
        model_inputs_ = inputs;
    }

    // Whether get_tolerance publishes the bound of get_reduction_shape. A kernel whose error
    // against exact convolution exceeds that bound returns false; get_tolerance then reports
    // TOLERANCE_UNAVAILABLE.
    virtual bool publishes_tolerance() const { return true; }

private:
    LaunchFn launch_fn_;
    KernelHandlesFn kernel_handles_               = nullptr;
    const perf_model::ConfigInputs* model_inputs_ = nullptr;
};

} // namespace hipconv
