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

// jitkcContextCreate, with a LocalCompiler: every compile through the context runs in this process.
jitkcStatus_t contextCreate(const jitkcContextOptions_t* opts,
                            std::shared_ptr<const worker::LocalCompiler> local,
                            jitkcContext_t** out);

// The parsed descriptor behind a kernel handle (the knob-space walker reads its constraints and lets).
const desc::Descriptor& descriptorOf(const jitkcKernel_t* k);

// The artifact behind a handle, and a handle for an artifact (destroy with jitkcArtifactDestroy).
const Artifact& artifactOf(const jitkcArtifact_t* a);
jitkcArtifact_t* wrapArtifact(Artifact a);

// The front end only (jitkc bir): descriptor + knobs + target -> BIR text, no code generation.
// Needs a context created with a LocalCompiler. Declines and errors come back as from jitkcCompile.
// opts: only its fusion request is used. locations: the BIR text carries source locations, exact
// float constants and the artifact notes (the front-end identity gate compares it).
jitkcStatus_t frontEnd(jitkcContext_t* ctx,
                       const jitkcKernel_t* k,
                       const jitkcKnobs_t* kn,
                       const char* target,
                       std::string& bir,
                       jitkcDiag_t** diag,
                       const jitkcCompileOptions_t* opts = nullptr,
                       bool locations = false);

} // namespace jitkc::api
