// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifndef GUARD_MIOPEN_SECURE_FS_HPP_
#define GUARD_MIOPEN_SECURE_FS_HPP_

#include <miopen/config.hpp>
#include <miopen/filesystem.hpp>

#include <string_view>

#ifndef _WIN32
#include <sys/types.h>
#endif

namespace miopen {

MIOPEN_INTERNALS_EXPORT fs::path GetUserScopedTempDir(std::string_view subdir);

MIOPEN_INTERNALS_EXPORT bool EnsureSecureDirectory(const fs::path& dir,
                                                   bool enforce_strict_perms = false);

MIOPEN_INTERNALS_EXPORT bool VerifySecureFile(const fs::path& file);

#ifndef _WIN32
MIOPEN_INTERNALS_EXPORT int OpenSecureFile(const fs::path& file, int flags, mode_t mode = 0600);
#endif

} // namespace miopen

#endif // GUARD_MIOPEN_SECURE_FS_HPP_
