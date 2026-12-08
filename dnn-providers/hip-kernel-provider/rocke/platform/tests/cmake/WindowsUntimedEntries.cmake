# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# The installed entries no Windows CI job has timed. The entry-time check
# (rocke/tools/check_entry_times.py check) fails a CI tier that runs an entry
# with no time recorded for its operating system, and a Windows time can only
# come from a Windows CI job's log. So Windows does not register these entries
# until a Windows job has run them and their times are recorded
# (check_entry_times.py record --column windows); then remove them here. Every
# other operating system registers them. Included from platform/CMakeLists.txt
# and InstalledPytestEntry.cmake, before any installed entry is registered.
include_guard(GLOBAL)

set(ROCKE_WINDOWS_UNTIMED_ENTRIES
    rocke_attention_arch_caps
    rocke_attention_bwd_dma_slab_int64
    rocke_attention_bwd_ring_slot_schedule
    rocke_attention_bwd_spec_reinit
    rocke_attention_tiled_2d_gfx942_spec_guards
    rocke_attention_unified_problem
    rocke_attention_unified_routing
    rocke_attention_unified_selectors
    rocke_buffer_load_hip
    rocke_gfx942_attention_4warp_gqa_lower_to_llvm
    rocke_library_attention_bwd_hipdnn_pytest
    rocke_library_attention_dense_bias_gpu_pytest
    rocke_library_attention_strided_gpu_pytest
    rocke_native_golden_ll)

# Set <out_var> to TRUE when this configure registers the installed entry
# <name>, else to FALSE and say why: Windows leaves out the entries of
# ROCKE_WINDOWS_UNTIMED_ENTRIES.
function(rocke_registers_installed_entry out_var name)
  if(WIN32 AND name IN_LIST ROCKE_WINDOWS_UNTIMED_ENTRIES)
    message(STATUS
            "rocKE: ${name} not registered on Windows (no Windows CI time "
            "recorded; tests/cmake/WindowsUntimedEntries.cmake)")
    set(${out_var} FALSE PARENT_SCOPE)
  else()
    set(${out_var} TRUE PARENT_SCOPE)
  endif()
endfunction()
