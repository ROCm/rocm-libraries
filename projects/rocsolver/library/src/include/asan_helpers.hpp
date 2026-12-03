// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifndef ROCSOLVER_ASAN_HELPERS_HPP
#define ROCSOLVER_ASAN_HELPERS_HPP

// ROCSOLVER_WITH_ASAN is set by CMake (common/CMakeLists.txt) for both host and
// device compilation. It is needed because with host-only ASan (e.g. TheRock
// HOST_ASAN, -Xarch_host -fsanitize=address) __SANITIZE_ADDRESS__ and
// __has_feature(address_sanitizer) are defined for the host pass only, and values
// used for both a kernel launch and the kernel itself would then disagree.
#if(defined(__SANITIZE_ADDRESS__) || (defined(__has_feature) && __has_feature(address_sanitizer))) \
    && !defined(ROCSOLVER_WITH_ASAN)
#error "AddressSanitizer is enabled but ROCSOLVER_WITH_ASAN is not defined; configure rocSOLVER with BUILD_ADDRESS_SANITIZER=ON (or THEROCK_SANITIZER=ASAN/HOST_ASAN) so host and device code agree"
#endif

#if defined(ROCSOLVER_WITH_ASAN) || defined(__SANITIZE_ADDRESS__) \
    || (defined(__has_feature) && __has_feature(address_sanitizer))
inline constexpr bool rocsolver_enable_asan = true;
/// Selects asan_val when building with AddressSanitizer, normal_val otherwise.
/// Works in preprocessor #define, __launch_bounds__, and constexpr initializers.
#define ROCSOLVER_ASAN_VALUE(asan_val, normal_val) (asan_val)
#else
inline constexpr bool rocsolver_enable_asan = false;
#define ROCSOLVER_ASAN_VALUE(asan_val, normal_val) (normal_val)
#endif

#endif
