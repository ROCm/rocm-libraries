// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// Test-side workarounds for known hip-kernel-provider issues, keyed by the
// upstream issue number so `git grep WORKAROUND_ISSUE_<n>` finds every site.
// Kept under src/tests/ so production TUs never include test workarounds.
//
// ----------------------------------------------------------------------------
// ROCm/rocm-libraries#17394 (ROCm/TheRock#8744, ROCm/rocm-systems#11693,
// ROCm/rocm-systems#15007) — On Linux with the in-tree amdgpu driver on
// large-BAR GPUs (prior to torvalds/linux@566ed98e48be / CVE-2026-143655 and
// torvalds/linux@11f1080ba1bd, first in Linux 7.4-rc3), hipMemUnmap goes
// through DRM_AMDGPU_GEM_VA with CPU page-table updates and returns without
// flushing the GPU TLB. Reusing a freed virtual address across back-to-back
// EndGuardedAllocation instances then aliases stale TLB translations onto
// live tensors whose physical pages were recycled from the freed handle.
//
// WORKAROUND_ISSUE_17394 defers hipMemAddressFree() on Linux until test
// program teardown (OnTestProgramEnd) while still calling hipMemUnmap() and
// hipMemRelease() immediately so no physical VRAM is held. Keeping the
// PROT_NONE virtual reservations prevents VA reuse within the test binary.
//
// To remove after CI runners move to amdgpu-dkms or a kernel with
// torvalds/linux@566ed98e48be and 11f1080ba1bd: `git grep WORKAROUND_ISSUE_17394`
// finds this define, the deferred-free path in
// FlydslSdpaObjectTestSupport.hpp, and TestEndGuardedAllocation.cpp. Delete
// this file if no other workarounds remain.
// ----------------------------------------------------------------------------
#ifdef __linux__
#define WORKAROUND_ISSUE_17394 1
#else
#define WORKAROUND_ISSUE_17394 0
#endif
