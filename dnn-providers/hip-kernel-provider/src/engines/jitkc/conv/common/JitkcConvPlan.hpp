// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <nlohmann/json.hpp>

#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"

/**
 * @file JitkcConvPlan.hpp
 * @brief What a jitkc convolution engine runs for one problem: its launches, in a fixed order,
 *        and the regions of the workspace they share. A spec states it (JitkcConvEngine.hpp,
 *        `plan`); the shared engine sizes the workspace from it, compiles every launch at plan
 *        build and runs them in order on the plan's stream.
 *
 * The plan is a pure function of the problem, the device and the UKD: host-only, no GPU work,
 * the same on every call, so match, workspace query, prepare and launch all see one plan.
 * The workspace is hipDNN's: the engine carves it into the plan's regions and never allocates.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// Region offsets in a workspace are multiples of this many bytes.
inline constexpr int64_t WORKSPACE_ALIGNMENT = 256;

/// Device memory assumed when the device does not report it: the cap is then a quarter of it.
inline constexpr int64_t FALLBACK_DEVICE_MEMORY_BYTES = int64_t{8} << 30;

/// One named region of a plan's workspace.
struct WorkspaceRegion
{
    std::string name;
    int64_t bytes = 0;
};

/// The tensors of the graph a launch may read or write, in forward roles.
enum class ConvOperand
{
    X,
    W,
    Y,
};

/// A pointer param of a launch and what it points at: a graph tensor, or (when @p region is
/// not empty) the start of a workspace region, either plus @p offsetBytes.
struct PointerBinding
{
    PointerBinding() = default;
    /// The three-field form every plan wrote before offsets existed stays valid:
    /// {"y", ConvOperand::Y, {}} or {"y", {}, "region"}.
    PointerBinding(std::string paramName,
                   ConvOperand boundOperand,
                   std::string boundRegion = {},
                   int64_t byteOffset = 0)
        : param(std::move(paramName))
        , operand(boundOperand)
        , region(std::move(boundRegion))
        , offsetBytes(byteOffset)
    {
    }

    std::string param;
    ConvOperand operand = ConvOperand::X;
    std::string region;
    /// Bytes added to the address: a sub-tensor of a graph tensor or a place inside a region
    /// (partials at a reflected tap). The spec keeps the result inside the tensor or region.
    int64_t offsetBytes = 0;
};

/// One kernel launch of a plan.
struct ConvLaunch
{
    /// For logs and errors ("main", "transpose_x", "reduce").
    std::string label;
    /// Empty: the UKD's own kernel. Otherwise the name of one of the engine's auxiliary kernels
    /// (its descriptor's `hipdnn.auxiliaries`), which the UKD names in its `jitkc_auxiliaries`
    /// metadata and which ships in the engine's descriptor tree; compiled with @p knobs.
    std::string auxiliary;
    /// An auxiliary launch: its knob vector. The UKD's own kernel: knobs overlaid on the UKD's
    /// vector (a per-problem variant, a `stage` of the same descriptor); empty, the UKD as is.
    /// Every name must be a knob of the descriptor and every value in its domain.
    hipdnn_plugin_sdk::ingestor::MetadataValues knobs;
    /// Pointer params. Empty: x, w and y on the graph's tensors.
    std::vector<PointerBinding> pointers;
    /// Integer params on top of the problem's (bindConvArgs), e.g. a split count.
    std::vector<std::pair<std::string, int64_t>> ints;
    /// Floating-point params (f32 or f64 by the descriptor), e.g. a reduce's alpha and beta.
    std::vector<std::pair<std::string, double>> floats;
};

/// A launch that applies a fused epilogue (FUSION): one that writes final y values.
struct EpilogueLaunch
{
    EpilogueLaunch() = default;
    /// {launch, firstImage} and {launch, firstImage, hook} as before the hook was added.
    EpilogueLaunch(size_t launchIndex,
                   int64_t firstImageIndex = 0,
                   std::optional<EpilogueHook> launchHook = std::nullopt)
        : launch(launchIndex)
        , firstImage(firstImageIndex)
        , hook(std::move(launchHook))
    {
    }

    /// Its index in ConvPlan::launches.
    size_t launch = 0;
    /// The batch index its hook's n = 0 stands for: a launch that writes one batch slice through
    /// a y bound at the slice's first image also reads every per-element epilogue operand that
    /// many images on. 0 when its n is the graph's own.
    int64_t firstImage = 0;
    /// The hook its kernel applies the epilogue at, when it is not the engine's (EPILOGUE_HOOK):
    /// e.g. a split reduce whose coordinates are not the main kernel's. Its fusion request and
    /// fixed epilogue args are built for this hook.
    std::optional<EpilogueHook> hook;
};

/// A launch whose grid the plan sets: workgroups along x, y and z replacing the descriptor's grid
/// formula (which follows from the problem), e.g. an unsplit head launch over fewer row tiles than
/// the problem has, before a split tail. Unset axes keep the descriptor's; set ones 1 to 2^32 - 1.
struct LaunchGrid
{
    /// Its index in ConvPlan::launches.
    size_t launch = 0;
    std::array<std::optional<int64_t>, 3> grid;
};

/// What a plan's runtime schedule (ConvPlan::runtime) sees at execute: the device the plan runs
/// on, and each prepared launch's compiled facts. Nothing here comes from the device the plan was
/// built on.
struct RuntimeDevice
{
    /// The executing device's compute units (hipDeviceAttributeMultiprocessorCount).
    int64_t computeUnits = 0;
    /// Per launch (ConvPlan::launches order): workgroups of it that fit one compute unit at once
    /// by its compiled registers and LDS (resourceWorkgroupsPerUnit); 0 when not known for the
    /// target.
    std::vector<int64_t> workgroupsPerUnit;
    /// Per launch: the compiled artifact's notes (metadata "notes"; an empty object when none).
    std::vector<nlohmann::json> notes;
};

/// One launch as the runtime schedule runs it.
struct RuntimeLaunch
{
    /// false: the launch is skipped on this device.
    bool run = true;
    /// Set: the launch's grid (workgroups along x, y, z) on this device, in place of the one
    /// prepared at plan build; every axis 1 to 2^32 - 1.
    std::optional<std::array<int64_t, 3>> grid;
};

/// The schedule of a plan on one device: one entry per launch, and the decision in words (logged).
struct RuntimeSchedule
{
    std::vector<RuntimeLaunch> launches;
    std::string decision;
};

/// What an engine runs for one problem.
struct ConvPlan
{
    std::vector<WorkspaceRegion> workspace;
    std::vector<ConvLaunch> launches;
    /// The one launch that applies a fused epilogue, at image 0 and the engine's hook: the form
    /// before epilogueLaunches, kept so plans that set it build unchanged. Set at most one of the
    /// two (checkPlan).
    std::optional<size_t> epilogueLaunch;
    /// The launches that apply a fused epilogue, each compiled with the fusion request: every one
    /// that writes final y values (one per batch slice of a sliced plan). Empty: the last launch.
    /// Name them when the last launch is not the one (a staging copy-out after the kernel that
    /// computes y) or when several launches write y.
    std::vector<EpilogueLaunch> epilogueLaunches;
    /// The launches whose grid the plan sets (LaunchGrid); every other launch takes its
    /// descriptor's.
    std::vector<LaunchGrid> launchGrids;
    /// Empty: every launch runs as prepared. Set: called once per (prepared plan, device) at the
    /// first execute on that device, with that device's facts; its schedule then runs or skips each
    /// launch and may set its grid. It must be a pure function of its argument and what it
    /// captured from the problem: the plan stays host-only and holds nothing of the device it was
    /// built on.
    std::function<RuntimeSchedule(const RuntimeDevice&)> runtime;
};

/// Workgroups of a compiled kernel that fit one compute unit at once, by its registers and LDS:
/// @p metadata is the artifact's metadata (jitkc.artifact/v0: resources vgpr (the unified count
/// on gfx90a, gfx942, gfx950), lds_bytes, wavefront_size), @p threads its workgroup size, @p arch
/// the target. 0 for a target this does not model (every target but gfx90a, gfx942, gfx950).
int64_t resourceWorkgroupsPerUnit(const nlohmann::json& metadata,
                                  int64_t threads,
                                  const std::string& arch);

/// The grid override of launch @p index of @p plan (ConvPlan::launchGrids): every axis unset when
/// the plan names none.
std::array<std::optional<int64_t>, 3> launchGridOf(const ConvPlan& plan, size_t index);

/// The launches of @p plan that apply a fused epilogue (ConvPlan::epilogueLaunches, else
/// ConvPlan::epilogueLaunch, else the last launch; the last two at image 0). @p plan has at least one launch (checkPlan).
std::vector<EpilogueLaunch> epilogueLaunchesOf(const ConvPlan& plan);

/// The first launch of epilogueLaunchesOf(@p plan): the epilogue launch of a plan with one.
size_t epilogueLaunchIndex(const ConvPlan& plan);

/// One launch's part in applying a fused epilogue (launchEpilogues).
struct LaunchEpilogue
{
    /// Compiled with the fusion request: an epilogue launch, and the graph has an epilogue.
    bool applies = false;
    /// Its EpilogueLaunch::firstImage; 0 unless it applies.
    int64_t firstImage = 0;
    /// The hook it applies the epilogue at: the epilogue launch's own, else the engine's.
    EpilogueHook hook;
    /// fusionRequest(epilogue, hook); empty unless it applies.
    std::string fusion;
};

/// For each launch of @p plan (checkPlan holds), how it applies @p epilogue: the epilogue
/// launches (epilogueLaunchesOf) at their own hook, else at @p engineHook.
std::vector<LaunchEpilogue> launchEpilogues(const ConvPlan& plan,
                                            const ConvEpilogue& epilogue,
                                            const EpilogueHook& engineHook);

/// The plan of an engine that states none: the UKD's own kernel, once, without workspace.
ConvPlan singleLaunchPlan();

/// Where each region of a plan's workspace starts, and its total size.
struct WorkspaceLayout
{
    std::vector<std::pair<std::string, int64_t>> offsets;
    int64_t totalBytes = 0;

    /// The offset of @p region; nullopt when the layout has no such region.
    std::optional<int64_t> offsetOf(const std::string& region) const;
};

/// Lays @p regions out in order, each at a multiple of WORKSPACE_ALIGNMENT. Nullopt, with the
/// reason in @p why, for a region that is unnamed, named twice or negative in size, or a total
/// past int64. A zero-byte region takes no space.
std::optional<WorkspaceLayout> carveWorkspace(const std::vector<WorkspaceRegion>& regions,
                                              std::string* why = nullptr);

/// The most workspace one plan may ask of @p device: a quarter of its memory (of
/// FALLBACK_DEVICE_MEMORY_BYTES when it reports none). A plan over it is declined at match.
int64_t workspaceCapBytes(const hipdnn_plugin_sdk::ingestor::DeviceProperties& device);

/// Empty when @p plan is runnable: at least one launch, its workspace carves within
/// @p capBytes, and every pointer binding names a param and an existing region. Else why not.
std::string checkPlan(const ConvPlan& plan, int64_t capBytes);

/// Why a compiled launch needs more LDS a workgroup than @p device reports, or "" when it fits.
/// gfx1250 only, as the hip kernel provider's gfx1250 rule: there a config's LDS (the code
/// object's static size plus the launch's dynamic size) is bounded by HIP's reported
/// sharedMemPerBlock as well as by the architecture's 320 KiB. Other targets keep their
/// architectural allowance even where a HIP stack reports less; a device that reports 0 is not
/// clamped. @p staticLds and @p dynamicLds are in bytes.
std::string overReportedLds(const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                            int64_t staticLds,
                            int64_t dynamicLds);

/// The UKD metadata field naming an engine's auxiliary kernels: a JSON object {name: path}, each
/// path relative to the UKD's directory (written by `jitkc hipdnn` from `hipdnn.auxiliaries`).
inline constexpr const char* AUXILIARIES_FIELD = "jitkc_auxiliaries";

/// The single-launch definition @p launch compiles from: @p main itself for the main launch
/// without knobs; with knobs, a `jitkc` definition of @p main's descriptor whose explicit knob
/// vector is @p main's (its `kernel_source.knobs`, its metadata without `jitkc_*` fields, or a
/// shipped object's `jitkc_artifact` knobs) overlaid by them, compiled strictly and memoized by
/// that vector;
/// for an auxiliary launch, a `jitkc` definition in @p main's directory and tree naming the
/// auxiliary's descriptor (from @p main's AUXILIARIES_FIELD) and the launch's knobs, so it
/// resolves, compiles and is memoized like any UKD.
/// @throws HipdnnPluginException INVALID_VALUE when @p main names no such auxiliary, or is not a
///         jitkc kernel a knob overlay can apply to.
hipdnn_plugin_sdk::ingestor::KernelDefinition
    launchDefinition(const hipdnn_plugin_sdk::ingestor::KernelDefinition& main,
                     const ConvLaunch& launch);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
