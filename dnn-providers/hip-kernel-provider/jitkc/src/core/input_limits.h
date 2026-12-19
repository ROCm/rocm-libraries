// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Size limits on the inputs a host reads (C API and jitkc CLI): descriptors, kernel files, modules, fusion
// requests, knob JSON and hipdnn catalog files, so no input can make the host allocate without bound. The defaults
// are far above any real input; JITKC_INPUT_LIMITS overrides them ("descriptor=8MiB,module=16MiB,modules=4096").
// A size over a limit is a diagnostic starting "input limit:" (C API failure class JITKC_FAILURE_INPUT_LIMIT).
#pragma once

#include <cstdint>
#include <string>

namespace jitkc
{

struct InputLimits
{
    uint64_t descriptor = uint64_t(4) << 20; // a descriptor's JSON
    uint64_t kernel = uint64_t(4) << 20; // a kernel file
    uint64_t module = uint64_t(4) << 20; // one module file (jitkc.import)
    uint64_t modulesTotal = uint64_t(64) << 20; // all the modules one kernel imports, together
    uint64_t moduleCount = 1024; // modules one kernel imports
    uint64_t fusion = uint64_t(1) << 20; // a fusion request's JSON
    uint64_t knobs = uint64_t(1) << 20; // a knob vector's JSON (jitkcKnobsSetJson)
    uint64_t catalog = uint64_t(64) << 20; // a descriptor's hipdnn catalog file (jitkc hipdnn)
};

// The limits: the defaults, with JITKC_INPUT_LIMITS applied. err: a malformed setting (the defaults are kept).
InputLimits inputLimits(std::string& err);

// "input limit: <what> is <size> bytes, more than the <limit>-byte limit on <kind> (JITKC_INPUT_LIMITS=<kind>=N
// changes it)". kind: descriptor, kernel, module, modules, fusion, knobs, catalog.
std::string
    inputLimitDiagnostic(const char* kind, const std::string& what, uint64_t size, uint64_t limit);

// True for a diagnostic inputLimitDiagnostic made.
bool isInputLimitDiagnostic(const std::string& msg);

// The deepest JSON nesting (objects and arrays) a host input may have. nlohmann's copy, compare and dump
// recurse once per level, so a deep document within the size limits would overflow the stack; jitkc's own
// documents nest under 15 levels.
constexpr int JSON_NESTING_LIMIT = 64;

// Every host JSON input (descriptor, fusion request, artifact metadata, knob and problem JSON, module digest
// lists, catalogs) passes this before nlohmann sees it. "" when text nests at most maxDepth levels, else
// "<what> nests deeper than <maxDepth> levels". A scan of the text only: malformed JSON is left to the parser.
std::string jsonNestingError(const std::string& text,
                             const std::string& what,
                             int maxDepth = JSON_NESTING_LIMIT);

} // namespace jitkc
