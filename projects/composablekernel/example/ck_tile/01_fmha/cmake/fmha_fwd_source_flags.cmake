# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

function(ck_tile_fmha_fwd_get_source_compile_options fwd_blob_name out_var)
  set(compile_options)
  # Keep the compiler scheduling mode used by the validated qr_tdm_sched, qr_tdm_fp8_sched and
  # qr_tdm_pingpong instances. The qr_tdm_pingpong instances that store the LSE
  # keep the default: built in this mode, which leaves the ALU dependency checks
  # to the compiler, they produce intermittently wrong O and LSE values.
  # Clang before 24 omits a required wait after the MX async scale loads in this mode.
  if(fwd_blob_name MATCHES "^fmha_fwd_d(64|128|192)_(fp16|bf16)_.*_qr_tdm_(sched|asm|pingpong_.*_nlse)(_.*)?_gfx125\\.cpp$"
     OR (fwd_blob_name MATCHES "^fmha_fwd_d[0-9]+_[a-z0-9]+_.*_qr_tdm_fp8_sched_.*_gfx125\\.cpp$"
         AND NOT (fwd_blob_name MATCHES "_mx_" AND DEFINED CMAKE_HIP_COMPILER_VERSION
                  AND CMAKE_HIP_COMPILER_VERSION VERSION_LESS 24)))
    list(APPEND compile_options -mllvm -amdgpu-expert-scheduling-mode)
  endif()
  # Same scheduling mode for the paged-KV counterpart (qr_pagedkv_tdm_sched),
  # which currently only ships the hdim=128 geometry.
  if(fwd_blob_name MATCHES "^fmha_fwd_pagedkv_d128_(fp16|bf16)_.*_qr_pagedkv_tdm_sched_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -amdgpu-expert-scheduling-mode)
  endif()
  # Break large PHIs so blockscale and non-MX D64 keep the loop-carried K group in dwords.
  if(fwd_blob_name MATCHES "^fmha_fwd_d[0-9]+_[a-z0-9]+_.*_qr_tdm_fp8_sched_.*_blockscale_ntrload_.*_gfx125\\.cpp$"
     OR fwd_blob_name MATCHES "^fmha_fwd_d64_[a-z0-9]+_.*_qr_tdm_fp8_sched_.*_(nqscale|pertensor|perhead)_ntrload_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -amdgpu-codegenprepare-force-break-large-phis)
  endif()
  # D128/D256 MX instances and D128 128x128 qr_tdm_{sched,asm} instances keep wave-uniform
  # branches (scale copy / 256-CU WGP-L2 dispatch) free of StructurizeCFG flow blocks so older
  # clang 24 builds (ROCm 10.1/10.2) stay within the 512-VGPR 2-waves/SIMD budget with zero
  # scratch spills.
  if(fwd_blob_name MATCHES "^fmha_fwd_d(128|256)_mxfp8[a-z0-9]*_.*_qr_tdm_fp8_sched_.*_gfx125\\.cpp$"
     OR fwd_blob_name MATCHES "^fmha_fwd_d128_(fp16|bf16)_.*_b128x128.*_qr_tdm_(sched|asm)_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -structurizecfg-skip-uniform-regions)
  endif()
  # D256 non-MX instances allocate better with the dummy register allocation priority advisor.
  if(fwd_blob_name MATCHES "^fmha_fwd_d256_fp8[a-z0-9]*_.*_qr_tdm_fp8_sched_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -regalloc-enable-priority-advisor=dummy)
  endif()
  # The fp8 family (fp8, fp8bf16, mxfp8, mxfp8bf16) qr_tdm instances use the same mode.
  if(fwd_blob_name MATCHES "^fmha_fwd_d[0-9]+_(mx)?fp8(bf16)?_.*_qr_tdm_v[rc]_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -amdgpu-expert-scheduling-mode)
    # gfx1250 enables packed fp32 through packed-fp32-single-sgpr-ops, which the kernel's
    # no-packed-fp32-ops attribute does not cover. Disabled for the whole TU so every function
    # keeps the same features and still inlines.
    list(APPEND compile_options -Xclang -target-feature -Xclang -packed-fp32-single-sgpr-ops)
  endif()
  # gfx1250 batch-prefill page-tile instances require expert scheduling mode and its contract
  # define; verified clang >= 24 builds also state compiler WMMA operand-WAR protection explicitly.
  if(fwd_blob_name MATCHES "^fmha_batch_prefill_d(64|128)_(fp16|bf16|fp8bf16)_.*_qr_tdm_(sched|fp8_sched)_.*\\.cpp$")
    list(APPEND compile_options -mllvm -amdgpu-expert-scheduling-mode
      -DCK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING=1)
    if(DEFINED CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS)
      list(APPEND compile_options
        "-DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS=${CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS}")
    elseif(DEFINED CMAKE_HIP_COMPILER_VERSION AND NOT CMAKE_HIP_COMPILER_VERSION VERSION_LESS 24)
      list(APPEND compile_options -DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS=1)
    endif()
  endif()
  # D128 16-bit batch-prefill page-tile instances keep wave-uniform branches (ballot O-rescale
  # skip, 256-CU WGP-L2 dispatch, and 8-wave M256 LO/HI specialization) free of StructurizeCFG
  # flow blocks so ROCm 10.2/10.3 stay within the 512-VGPR 2-waves/SIMD budget with zero spills.
  if(fwd_blob_name MATCHES "^fmha_batch_prefill_d128_(fp16|bf16)_.*_qr_tdm_sched_.*\\.cpp$")
    list(APPEND compile_options -mllvm -structurizecfg-skip-uniform-regions)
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
