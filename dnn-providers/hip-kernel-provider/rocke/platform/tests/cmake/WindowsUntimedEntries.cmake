# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# The installed entries with no Windows time. The entry-time check
# (rocke/tools/check_entry_times.py check) fails a CI tier that runs an entry
# with no time recorded for its operating system, so a Windows configure leaves
# these entries out unless ROCKE_REGISTER_WINDOWS_UNTIMED_ENTRIES is ON. To give
# one its first Windows time, configure a Windows host with that option on, run
# the entry (ctest -V -R '^<entry>$' in the install), record the log
# (check_entry_times.py record --column windows, with a --source that says it is
# a local run), and remove the entry here; a Windows CI job then registers it,
# and its log re-records the time. Every other operating system registers them.
# Included from platform/CMakeLists.txt and InstalledPytestEntry.cmake, before
# any installed entry is registered.
include_guard(GLOBAL)

option(ROCKE_REGISTER_WINDOWS_UNTIMED_ENTRIES
       "Register on Windows the installed entries with no Windows time, to time them on a Windows host"
       OFF)

set(ROCKE_WINDOWS_UNTIMED_ENTRIES
    rocke_attention_arch_caps
    rocke_attention_bwd_dma_slab_int64
    rocke_attention_bwd_ring_slot_schedule
    rocke_attention_bwd_spec_reinit
    rocke_attention_mask_type
    rocke_attention_dense_gfx942_spec
    rocke_attention_dense_helpers
    rocke_attention_tiled_2d_gfx942_spec_guards
    rocke_attention_unified_problem
    rocke_attention_unified_routing
    rocke_attention_unified_selectors
    rocke_buffer_load_hip
    rocke_gfx942_attention_4warp_gqa_lower_to_llvm
    rocke_gfx942_attention_dense_builder_host
    rocke_library_attention_bwd_hipdnn_pytest
    rocke_library_attention_dense_bias_gpu_pytest
    rocke_library_attention_strided_gpu_pytest
    rocke_library_gfx942_dense_builder_pytest
    rocke_native_golden_ll)

# Set <out_var> to TRUE when this configure registers the installed entry
# <name>, else to FALSE and say why: Windows leaves out the entries of
# ROCKE_WINDOWS_UNTIMED_ENTRIES unless ROCKE_REGISTER_WINDOWS_UNTIMED_ENTRIES is ON.
function(rocke_registers_installed_entry out_var name)
  if(WIN32 AND name IN_LIST ROCKE_WINDOWS_UNTIMED_ENTRIES
     AND NOT ROCKE_REGISTER_WINDOWS_UNTIMED_ENTRIES)
    message(STATUS
            "rocKE: ${name} not registered on Windows (no Windows time recorded; "
            "-DROCKE_REGISTER_WINDOWS_UNTIMED_ENTRIES=ON registers it to time it; "
            "tests/cmake/WindowsUntimedEntries.cmake)")
    set(${out_var} FALSE PARENT_SCOPE)
  else()
    set(${out_var} TRUE PARENT_SCOPE)
  endif()
endfunction()
