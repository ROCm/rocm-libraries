// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <string>

namespace hipdnn_backend::plugin
{

/// The code revisions of one engine, which the unified cache keys engine results on (RFC 0026
/// §7.1, §7.4). See hipdnnEnginePluginGetEngineRevisions for what each string covers.
struct EngineRevisions
{
    /// Changes whenever what the engine would pick for a graph can change.
    std::string selector;

    /// Changes whenever the code the engine runs can change for the same pick.
    std::string codegen;

    /// True when the plugin reported these through hipdnnEnginePluginGetEngineRevisions; false
    /// when they are the host's fallback from the plugin library, or empty.
    bool reported = false;
};

} // namespace hipdnn_backend::plugin
