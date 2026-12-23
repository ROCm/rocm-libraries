#pragma once

#include "conv_kernel.h"
#include "hip_util.h"
#include "internal_api.h"
#include "hipconv/conv_params.hpp"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace hipconv::explicit_gemm
{

// Thrown when a hipBLASLt API call returns a non-success status.
//
// A HipError, so launch() returns it as hipErrorUnknown; hipErrorNotSupported is reserved for
// a GEMM hipBLASLt has no algorithm for, or cannot launch in fprop or dgrad. A refused wgrad
// launch returns hipErrorUnknown. status() carries hipBLASLt's own code.
class HipblasltError : public HipError
{
public:
    HipblasltError(hipblasStatus_t status, const char* where)
        : HipError(hipErrorUnknown,
                   std::string("hipBLASLt error in ") + where + ": " +
                       std::to_string(static_cast<int>(status)))
        , status_(status)
    {
    }

    hipblasStatus_t status() const noexcept { return status_; }

private:
    hipblasStatus_t status_;
};

// The hipBLASLt workspace a wgrad GEMM launch takes, and the most its algorithm may use.
//
// A constant, so the size a caller allocates depends on no device. It covers every gfx950 top
// pick #282 found, whose Stream-K workspaces hold fp32 partial tiles.
inline constexpr std::size_t GEMM_WORKSPACE_BYTES = std::size_t{128} << 20;

// The hipBLASLt workspace a GEMM in `direction` takes; none for fprop and dgrad.
//
// docs/explicit-gemm-workspace.md: hipBLASLt before rocm-libraries #11691 can return wrong
// results from Stream-K's fix-up on gfx950.
constexpr std::size_t gemm_workspace_bytes(Direction direction)
{
    return direction == Direction::Wgrad ? GEMM_WORKSPACE_BYTES : 0;
}

// Whether `par`'s N × P × Q, the rows of its GEMM, fits in int64.
constexpr bool gemm_rows_in_int64_range(const ConvParams& par)
{
    int64_t rows = 0;
    return !__builtin_mul_overflow(int64_t{par.n}, int64_t{par.p}, &rows) &&
           !__builtin_mul_overflow(rows, int64_t{par.q}, &rows);
}

// The GEMM a layer runs, with the algorithm hipBLASLt chose for it on each device it launched on.
class GemmPlan;

// The plan for `par`'s GEMM, before any launch; queries no device.
std::shared_ptr<GemmPlan> make_gemm_plan(const ConvParams& par);

// The tiling of a hipBLASLt kernel, read from its Tensile name: macro-tile MT<m>x<n>x<depth>,
// workgroup WG<x>_<y>_<z> and global split-U GSU<splits>.
//
// splits is 0 where hipBLASLt sets the split at launch: a name with GSU0, with GSUn1 (GSU-1), or
// without the field. Tensile allows GSU0 only for a persistent (Stream-K) kernel.
struct KernelTile
{
    int mt_m, mt_n, depth, block, splits;
};

// The tiling in `name`, or none when the name lacks a macro-tile or workgroup field.
HIPCONV_INTERNAL_API std::optional<KernelTile> parse_kernel_name(const std::string& name);

// The cost of `par`'s GEMM.
//
// With dev.ordinal set and a kernel found, the grid, block and MFMA FLOPs are those of the kernel
// hipBLASLt selects on that device, with M, N and K padded to its macro-tile, and A is read once
// per macro-tile column and B once per macro-tile row. Otherwise grid and block are 0, the MFMA
// FLOPs are 2 × M × N × K and A and B are read once each.
HIPCONV_INTERNAL_API PassCost gemm_cost(const Device& dev, const ConvParams& par);

// Resolve `plan`'s algorithm on the stream's device, as the plan's first launch on that device
// would.
//
// Throws HipError(hipErrorNotSupported) when hipBLASLt has no algorithm for the GEMM.
void resolve_gemm(GemmPlan& plan, hipStream_t stream);

// Launch `plan`'s GEMM. The first launch on the stream's device resolves its algorithm there.
//
// `workspace` holds gemm_workspace_bytes of the layer's direction, and may be null if that is 0.
//
// Deterministic on one device; the explicit-GEMM kernels keep ConvKernel::is_deterministic's true.
//
// hipBLASLt's gfx950 and gfx1250 kernels add the partial sums over K in a fixed order, without
// atomics. hipBLASLt does not guarantee this; spec_driven_test relaunches each case to check.
void launch_gemm(GemmPlan& plan,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream);

} // namespace hipconv::explicit_gemm
