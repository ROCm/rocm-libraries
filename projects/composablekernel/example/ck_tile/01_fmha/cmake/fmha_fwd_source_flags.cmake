# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

function(ck_tile_fmha_fwd_get_source_compile_options fwd_blob_name out_var)
  set(compile_options)
  # Expert scheduling mode (the compiler, not the hardware, inserts the ALU dependency waits)
  # for the qr_tdm_sched (fp16/bf16) and qr_tdm_fp8_sched instances and the forward
  # qr_tdm_pingpong ones at either input width, but the 16-bit ones that store the LSE and
  # sync an fp32 row sum across lanes every trip: dropout's, and the 16-row tiles that
  # exchange S (d512's). Those stay in the default mode, where the hardware holds an
  # instruction until its operands are written; the other instances sync their row sums once,
  # after the main loop. The pipeline refuses to compile such an instance with
  # CK_TILE_FMHA_FWD_EXPERT_SCHEDULING, defined here with the option, so an instance the
  # pipeline refuses cannot be built in this mode through this function; an instance the name
  # match leaves out builds in the default mode, and the global CK_ENABLE_EXPERT_SCHEDULING
  # option, which sets the mode without the definition, is outside this check. (The split-KV
  # instances, fmha_fwd_splitkv_*, keep the default.)
  # Clang before 24 omits a required wait after the MX async scale loads in this mode (both
  # pipelines stage MX scales so).
  set(expert_scheduling
      -mllvm -amdgpu-expert-scheduling-mode -DCK_TILE_FMHA_FWD_EXPERT_SCHEDULING=1)
  set(pingpong_or_fp8_sched
      "^fmha_fwd_d[0-9]+_[a-z0-9]+_.*_qr_tdm_(pingpong|fp8_sched)(_.*)?_gfx125\\.cpp$")
  string(CONCAT per_trip_row_sum_sync
         "^fmha_fwd_d[0-9]+_(fp16|bf16)_.*"
         "(_lse_dropout_|_b16x[0-9x]+_r1x[2-9]x1_r1x[0-9]x1_.*_lse_)")
  if(fwd_blob_name MATCHES "^fmha_fwd_d(64|128|192)_(fp16|bf16)_.*_qr_tdm_sched(_.*)?_gfx125\\.cpp$"
     OR (fwd_blob_name MATCHES "${pingpong_or_fp8_sched}"
         AND NOT fwd_blob_name MATCHES "${per_trip_row_sum_sync}"
         AND NOT (fwd_blob_name MATCHES "_mx_" AND DEFINED CMAKE_HIP_COMPILER_VERSION
                  AND CMAKE_HIP_COMPILER_VERSION VERSION_LESS 24)))
    list(APPEND compile_options ${expert_scheduling})
  endif()
  # Break large PHIs so blockscale and non-MX D64 keep the loop-carried K group in dwords.
  if(fwd_blob_name MATCHES "^fmha_fwd_d[0-9]+_[a-z0-9]+_.*_qr_tdm_fp8_sched_.*_blockscale_ntrload_.*_gfx125\\.cpp$"
     OR fwd_blob_name MATCHES "^fmha_fwd_d64_[a-z0-9]+_.*_qr_tdm_fp8_sched_.*_(nqscale|pertensor|perhead)_ntrload_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -amdgpu-codegenprepare-force-break-large-phis)
  endif()
  # D128/D256 MX instances keep the scale copy's uniform branches free of StructurizeCFG flow flags.
  if(fwd_blob_name MATCHES "^fmha_fwd_d(128|256)_mxfp8[a-z0-9]*_.*_qr_tdm_fp8_sched_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -structurizecfg-skip-uniform-regions)
  endif()
  # D256 non-MX instances allocate better with the dummy register allocation priority advisor.
  if(fwd_blob_name MATCHES "^fmha_fwd_d256_fp8[a-z0-9]*_.*_qr_tdm_fp8_sched_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -regalloc-enable-priority-advisor=dummy)
  endif()
  # The fp8 family (fp8, fp8bf16, mxfp8, mxfp8bf16) qr_tdm instances use the same mode.
  if(fwd_blob_name MATCHES "^fmha_fwd_d[0-9]+_(mx)?fp8(bf16)?_.*_qr_tdm_v[rc]_.*_gfx125\\.cpp$")
    list(APPEND compile_options ${expert_scheduling})
    # gfx1250 enables packed fp32 through packed-fp32-single-sgpr-ops, which the kernel's
    # no-packed-fp32-ops attribute does not cover. Disabled for the whole TU so every function
    # keeps the same features and still inlines.
    list(APPEND compile_options -Xclang -target-feature -Xclang -packed-fp32-single-sgpr-ops)
  endif()
  set(${out_var} "${compile_options}" PARENT_SCOPE)
endfunction()

# Apply the per-source options above when the targets include any gfx125 family arch.
function(ck_tile_fmha_fwd_apply_source_compile_options inst_targets)
  list(FILTER inst_targets INCLUDE REGEX "^gfx125")
  if(NOT inst_targets)
    return()
  endif()
  foreach(fwd_blob IN LISTS ARGN)
    get_filename_component(fwd_blob_name "${fwd_blob}" NAME)
    ck_tile_fmha_fwd_get_source_compile_options("${fwd_blob_name}" fwd_blob_compile_options)
    if(fwd_blob_compile_options)
      set_property(SOURCE "${fwd_blob}" APPEND PROPERTY COMPILE_OPTIONS ${fwd_blob_compile_options})
    endif()
  endforeach()
endfunction()
