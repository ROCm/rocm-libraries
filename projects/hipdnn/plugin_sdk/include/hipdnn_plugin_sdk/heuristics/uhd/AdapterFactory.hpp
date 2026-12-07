// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <memory>
#include <string>

#include <hipdnn_plugin_sdk/heuristics/uhd/UhdConfig.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/CustomLibraryAdapter.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/IUhdAdapter.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/LinearDataAdapter.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/MlpDataAdapter.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/NativeAdapter.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/TableAdapter.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/TreeDataAdapter.hpp>
#ifdef HIPDNN_UHD_ENABLE_ONNX
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/OnnxAdapter.hpp>
#endif

/// @file AdapterFactory.hpp
/// @brief Builds the scorer a UhdConfig names.
namespace hipdnn_plugin_sdk::uhd
{
#ifdef HIPDNN_UHD_ENABLE_ONNX
inline namespace uhd_onnx_on
#else
inline namespace uhd_onnx_off
#endif
{

/// @brief Construct the adapter @p cfg names, or nullptr if it cannot be built.
///
/// nullptr never changes applicability. `static_order` always yields nullptr (it is ranked
/// by declared order). `onnx` is built only in a binary that defines HIPDNN_UHD_ENABLE_ONNX
/// and links ONNX Runtime (HIPDNN_ENABLE_UHD_ONNX); elsewhere it yields nullptr.
inline std::shared_ptr<IUhdAdapter> makeUhdAdapter(const UhdConfig& cfg)
{
    if(cfg.adapterType == "tree_data")
    {
        if(!cfg.modelArtifactPath.empty())
        {
            // A grouped model chooses its group, so it applies RFC 0019 §8.3's score rule
            // itself and needs the transform and metric.
            return TreeDataAdapter::load(cfg.modelArtifactPath,
                                         cfg.featuresHash,
                                         cfg.modelHash,
                                         cfg.objective,
                                         cfg.scoreTransform,
                                         cfg.scoreMetric);
        }
    }
    else if(cfg.adapterType == "table")
    {
        if(!cfg.modelArtifactPath.empty())
        {
            // modelHash is the content identity caches key on; the adapter verifies it.
            return TableAdapter::load(cfg.modelArtifactPath, cfg.featuresHash, cfg.modelHash);
        }
    }
    else if(cfg.adapterType == "linear_data")
    {
        if(!cfg.modelArtifactPath.empty())
        {
            // A within-catalog ranker: objective and score are fixed by the model (the
            // parser refuses a descriptor declaring otherwise), so only identity is passed.
            return LinearDataAdapter::load(cfg.modelArtifactPath, cfg.featuresHash, cfg.modelHash);
        }
    }
    else if(cfg.adapterType == "mlp_data")
    {
        if(!cfg.modelArtifactPath.empty())
        {
            // The artifact names the metric whose log it predicts, which must be the UHD's.
            return MlpDataAdapter::load(
                cfg.modelArtifactPath, cfg.featuresHash, cfg.scoreMetric, cfg.modelHash);
        }
    }
#ifdef HIPDNN_UHD_ENABLE_ONNX
    else if(cfg.adapterType == "onnx")
    {
        if(!cfg.modelArtifactPath.empty())
        {
            // The model's metadata names its metric, which must be the UHD's.
            return OnnxAdapter::load(
                cfg.modelArtifactPath, cfg.featuresHash, cfg.scoreMetric, cfg.modelHash);
        }
    }
#endif
    else if(cfg.adapterType == "native")
    {
        // In-process scorer; nothing is loaded from disk (RFC 0019 §7.1).
        if(!cfg.nativeSymbol.empty())
        {
            return NativeAdapter::resolve(
                cfg.nativeSymbol, cfg.featuresSignature.size(), cfg.featuresHash);
        }
    }

    else if(cfg.adapterType == "custom_library")
    {
#ifdef _WIN32
        // A descriptor names one library file and one digest, so it cannot name a Windows
        // build beside the Linux one (RFC 0019 §7.3).
        HIPDNN_SDK_LOG_ERROR("uhd: custom_library models are not supported on Windows; "
                             << cfg.modelArtifactPath << " is not loaded");
#else
        if(!cfg.modelArtifactPath.empty() && !cfg.customLibrarySymbol.empty())
        {
            return CustomLibraryAdapter::load(cfg.modelArtifactPath,
                                              cfg.customLibrarySymbol,
                                              cfg.featuresSignature.size(),
                                              cfg.featuresHash,
                                              cfg.modelHash);
        }
        HIPDNN_SDK_LOG_ERROR("uhd: custom_library needs both a model artifact path and a "
                             "symbol name; scorer unavailable");
#endif
    }

    return nullptr;
}

} // namespace uhd_onnx_on / uhd_onnx_off

} // namespace hipdnn_plugin_sdk::uhd

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
