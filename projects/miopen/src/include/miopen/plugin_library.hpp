// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <miopen/filesystem.hpp>

#include <string>

// Opening the per-GPU plugin libraries that MIOpen installs beside itself (MIOpenCK*_<gfx>).
namespace miopen {
namespace plugin_library {

/// The device name up to its first ':', which drops target features such as ":sramecc+:xnack-".
std::string StripDeviceSuffix(const std::string& device_name);

/// The directory of the loaded MIOpen library, with symlinks resolved, or an empty path.
fs::path GetOwningModuleDirectory();

/// Opens `library_path` with local symbol binding; returns nullptr on failure.
void* Open(const fs::path& library_path);

/// Opens `filename` from the directory `env_dir` names when it is not empty, else from
/// GetOwningModuleDirectory(), else through the default library search path; returns nullptr when
/// all three fail.
void* OpenFromSearchPath(const fs::path& filename, const std::string& env_dir);

void Close(void* handle);

/// The message of the calling thread's last failed Open or Resolve.
std::string GetLastError();

/// The address of `symbol_name` in `handle`, or nullptr.
void* Resolve(void* handle, const char* symbol_name);

} // namespace plugin_library
} // namespace miopen
