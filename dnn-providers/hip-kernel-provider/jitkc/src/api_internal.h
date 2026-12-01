// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Internal entry points of the C API library for programs that link the static libraries directly
// (jitkc, tests). Not exported from libjitkc and not part of the C API.
#pragma once

#include "core/compiler.h"
#include "jitkc/jitkc.h"
#include "worker/client.h"

#include <memory>

namespace jitkc::api
{

// jitkc_context_create, with a LocalCompiler: every compile through the context runs in this process.
jitkc_status contextCreate(const jitkc_context_options* opts,
                           std::shared_ptr<const worker::LocalCompiler> local,
                           jitkc_context** out);

// The artifact behind a handle, and a handle for an artifact (destroy with jitkc_artifact_destroy).
const Artifact& artifactOf(const jitkc_artifact* a);
jitkc_artifact* wrapArtifact(Artifact a);

// The front end only (jitkc bir): descriptor + knobs + target -> BIR text, no code generation.
// Needs a context created with a LocalCompiler. Declines and errors come back as from jitkc_compile.
jitkc_status frontEnd(jitkc_context* ctx,
                      const jitkc_kernel* k,
                      const jitkc_knobs* kn,
                      const char* target,
                      std::string& bir,
                      jitkc_diag** diag);

} // namespace jitkc::api
