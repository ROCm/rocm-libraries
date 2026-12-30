# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Resource check for BlockFmhaPipelineQRKSVSTdmSched / BlockFmhaPipelineQRKSVSTdmAsm kernels
# linked into an FMHA test binary.
# Every FP16/BF16 scheduled kernel is tuned for zero scratch / zero VGPR spills, and each
# workgroup occupancy tier on gfx125x (1,024 VGPRs/SIMD, 128 threads = 1 wave/SIMD/WG) must stay
# within its per-wave VGPR ceiling: <= 1,024 for o1, <= 512 for o2, and <= 336 for o3.
# A compiler or policy change that spills to scratch would still pass numerical tests, so fail
# visibly at link / CTest time instead.
#
# Extracts gfx125x code objects from TEST_BINARY (llvm-objdump --offloading), reads AMDGPU
# metadata (llvm-readelf --notes), and requires .private_segment_fixed_size == 0,
# .vgpr_spill_count == 0, and .vgpr_count <= tier ceiling for every scheduled kernel.
#
# Usage: cmake -DTEST_BINARY=<exe> -DLLVM_OBJDUMP=<llvm-objdump> -DLLVM_READELF=<llvm-readelf>
#              [-DEXPECTED_MIN_KERNELS=<n>] [-DEXPECTED_MIN_D128_512_KERNELS=<n>]
#              [-DEXPECTED_MIN_M128N256_ASM_KERNELS=<n>] [-DEXPECTED_MIN_M128N128_ASM_KERNELS=<n>]
#              [-DEXPECTED_MIN_BP_M256N64_ASM_KERNELS=<n>] [-DEXPECTED_MIN_BP_M128N64_ASM_KERNELS=<n>]
#              [-DDELETE_ON_FAILURE=ON] -DWORK_DIR=<dir>
#              -P check_qr_tdm_sched_resources.cmake

foreach(var TEST_BINARY LLVM_OBJDUMP LLVM_READELF WORK_DIR)
    if(NOT DEFINED ${var} OR "${${var}}" STREQUAL "")
        message(FATAL_ERROR "check_qr_tdm_sched_resources: ${var} is not set")
    endif()
endforeach()

if(NOT DEFINED EXPECTED_MIN_KERNELS OR "${EXPECTED_MIN_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_KERNELS 1)
endif()
if(NOT DEFINED EXPECTED_MIN_D128_512_KERNELS OR "${EXPECTED_MIN_D128_512_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_D128_512_KERNELS 0)
endif()
if(NOT DEFINED EXPECTED_MIN_M128N256_ASM_KERNELS OR "${EXPECTED_MIN_M128N256_ASM_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_M128N256_ASM_KERNELS 0)
endif()
if(NOT DEFINED EXPECTED_MIN_M128N128_ASM_KERNELS OR "${EXPECTED_MIN_M128N128_ASM_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_M128N128_ASM_KERNELS 0)
endif()
if(NOT DEFINED EXPECTED_MIN_BP_M256N64_ASM_KERNELS OR "${EXPECTED_MIN_BP_M256N64_ASM_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_BP_M256N64_ASM_KERNELS 0)
endif()
if(NOT DEFINED EXPECTED_MIN_BP_M128N64_ASM_KERNELS OR "${EXPECTED_MIN_BP_M128N64_ASM_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_BP_M128N64_ASM_KERNELS 0)
endif()

macro(_fail_resource_check msg)
    file(REMOVE_RECURSE "${WORK_DIR}")
    if(DELETE_ON_FAILURE)
        file(REMOVE "${TEST_BINARY}")
    endif()
    message(FATAL_ERROR "${msg}")
endmacro()

# Reusable build-time ISA safety gate for gfx1250 hybrid inline-ASM FMHA kernels.
# Verifies entry/exit sentinels, required TDM/WSM0/MSB0/ordered-LDS-flush/cluster-sync/dtype ops,
# and (for multi-bank 512/1024-VGPR kernels) ZERO compiler high-VGPR (>=v256) or s_set_vgpr_msb
# leaks before ASM entry or between ASM exit and hot s_endpgm / 0x7654322e cold reservation marker.
function(check_gfx1250_asm_kernel_isa)
    set(options
        REQUIRE_TDM_LOAD
        REQUIRE_TDM_STORE
        REQUIRE_ORDERED_LDS_FLUSH
        REQUIRE_ENTRY_LDS_FLUSH
        REQUIRE_OUTSIDE_TDM_LOAD_FLUSH
        REQUIRE_EXIT_LDS_FLUSH
        REQUIRE_ENTRY_WSM0
        REQUIRE_EXIT_MSB_RESET
        FORBID_MSB_OPS
        REQUIRE_GLOBAL_STORE_B128
        CHECK_CLUSTER_SYNC
        IS_HC4
        CHECK_DTYPE
        IS_FP16
        CHECK_HIGH_VGPR_LEAKS)
    set(oneValueArgs
        CODE_OBJECT
        KERNEL_NAME
        LABEL
        SENTINEL_SGPR
        PRE_ENTRY_ALLOW_INSNS
        OUT_FAILURES)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "" ${ARGN})

    if(NOT DEFINED ARG_PRE_ENTRY_ALLOW_INSNS OR "${ARG_PRE_ENTRY_ALLOW_INSNS}" STREQUAL "")
        set(ARG_PRE_ENTRY_ALLOW_INSNS 2)
    endif()

    set(_local_failures "${${ARG_OUT_FAILURES}}")

    execute_process(COMMAND "${LLVM_OBJDUMP}" -d --mcpu=gfx1250
                            "--disassemble-symbols=${ARG_KERNEL_NAME}" "${ARG_CODE_OBJECT}"
                    RESULT_VARIABLE rc
                    OUTPUT_VARIABLE disasm)
    if(NOT rc EQUAL 0)
        _fail_resource_check(
            "llvm-objdump -d failed (${rc}) for ${ARG_KERNEL_NAME} in ${ARG_CODE_OBJECT}")
    endif()

    string(REPLACE "\n" ";" dlines "${disasm}")
    set(idx 0)
    set(asm_start_idx -1)
    set(asm_end_idx -1)
    set(endpgm_idx -1)
    set(has_tdm_load FALSE)
    set(has_tdm_store FALSE)
    set(has_lds_flush FALSE)
    set(saw_flush_pending FALSE)
    set(flush_wait_ready FALSE)
    set(has_ordered_lds_flush TRUE)
    set(has_entry_lds_flush FALSE)
    set(entry_flush_pending FALSE)
    set(has_exit_lds_flush FALSE)
    set(exit_flush_pending FALSE)
    set(has_any_msb_op FALSE)
    set(has_global_store_b128 FALSE)
    set(has_csig FALSE)
    set(has_cwait FALSE)
    set(has_entry_wsm0 FALSE)
    set(has_exit_msb_reset FALSE)
    set(prev_dline "")
    set(has_wmma_bf16 FALSE)
    set(has_wmma_f16 FALSE)
    set(has_cvt_bf16 FALSE)
    set(has_cvt_f16 FALSE)
    set(sym_base -1)

    set(_entry_pat "s_mov_b32[ 	]+${ARG_SENTINEL_SGPR},[ 	]+0x76543210")
    set(_exit_pat  "s_mov_b32[ 	]+${ARG_SENTINEL_SGPR},[ 	]+0x7654321f")
    set(_cold_pat  "s_mov_b32[ 	]+s[0-9]+,[ 	]+0x7654322e")
    set(_cf_pat    "[ 	](s_branch|s_cbranch_[a-z0-9_]+|s_setpc_b64|s_swappc_b64|s_endpgm)([ 	]|$)")

    foreach(dline ${dlines})
        if(sym_base EQUAL -1 AND dline MATCHES "^([0-9a-fA-F]+) <")
            math(EXPR sym_base "0x${CMAKE_MATCH_1}")
        endif()
        if(sym_base GREATER_EQUAL 0 AND
           dline MATCHES "[ 	]s_c?branch" AND
           dline MATCHES "<[^>]+[+]0x([0-9a-fA-F]+)>")
            math(EXPR _tpc "${sym_base} + 0x${CMAKE_MATCH_1}")
            set(_bt_${_tpc} TRUE)
        endif()
        if(endpgm_idx EQUAL -1)
            if(asm_start_idx EQUAL -1 AND dline MATCHES "${_entry_pat}")
                set(asm_start_idx ${idx})
            elseif(NOT asm_start_idx EQUAL -1 AND asm_end_idx EQUAL -1 AND
                   dline MATCHES "${_exit_pat}")
                set(asm_end_idx ${idx})
                if(prev_dline MATCHES "s_set_vgpr_msb[ 	]+(0x)?0([^0-9a-fA-F]|$)")
                    set(has_exit_msb_reset TRUE)
                endif()
            endif()
            if(dline MATCHES "s_set_vgpr_msb")
                set(has_any_msb_op TRUE)
            endif()
            if(asm_start_idx EQUAL -1 AND dline MATCHES "HW_REG_WAVE_SCHED_MODE.*,[ 	]*0([^0-9]|$)")
                set(has_entry_wsm0 TRUE)
            endif()
            if(asm_start_idx EQUAL -1)
                if(dline MATCHES "ds_or_b32")
                    set(entry_flush_pending TRUE)
                elseif(entry_flush_pending AND dline MATCHES "s_wait_dscnt[ 	]+(0x0+|0)([^0-9a-fA-F]|$)")
                    set(has_entry_lds_flush TRUE)
                    set(entry_flush_pending FALSE)
                elseif(dline MATCHES "tensor_load_to_lds")
                    # A pre-ASM C++ TDM load (e.g. M128xN64 Wave-0 Q TDM) must not let its own
                    # pre-TDM flush satisfy the separate all-wave bridge flush before ASM entry.
                    set(has_entry_lds_flush FALSE)
                    set(entry_flush_pending FALSE)
                elseif(dline MATCHES "${_cf_pat}")
                    set(entry_flush_pending FALSE)
                endif()
            endif()
            if(NOT asm_end_idx EQUAL -1)
                if(dline MATCHES "ds_or_b32")
                    set(exit_flush_pending TRUE)
                elseif(exit_flush_pending AND dline MATCHES "s_wait_dscnt[ 	]+(0x0+|0)([^0-9a-fA-F]|$)")
                    set(has_exit_lds_flush TRUE)
                    set(exit_flush_pending FALSE)
                elseif(dline MATCHES "${_cf_pat}")
                    set(exit_flush_pending FALSE)
                endif()
            endif()
            if(NOT asm_start_idx EQUAL -1)
                if(dline MATCHES "tensor_load_to_lds")
                    set(has_tdm_load TRUE)
                endif()
                if(dline MATCHES "global_store_b128")
                    set(has_global_store_b128 TRUE)
                endif()
                if(dline MATCHES "ds_or_b32")
                    set(has_lds_flush TRUE)
                    set(saw_flush_pending TRUE)
                    set(flush_wait_ready FALSE)
                endif()
                if(saw_flush_pending AND dline MATCHES "s_wait_dscnt[ 	]+(0x0+|0)([^0-9a-fA-F]|$)")
                    set(flush_wait_ready TRUE)
                    set(saw_flush_pending FALSE)
                endif()
                if(dline MATCHES "tensor_store_from_lds")
                    set(has_tdm_store TRUE)
                    if(NOT flush_wait_ready)
                        set(has_ordered_lds_flush FALSE)
                    endif()
                endif()
                if(dline MATCHES "s_barrier_signal[ 	]+-3")
                    set(has_csig TRUE)
                endif()
                if(dline MATCHES "s_barrier_wait[ 	]+(-3|0xfffd)")
                    set(has_cwait TRUE)
                endif()
                if(dline MATCHES "v_wmma_f32_16x16x32_bf16")
                    set(has_wmma_bf16 TRUE)
                endif()
                if(dline MATCHES "v_wmma_f32_16x16x32_f16")
                    set(has_wmma_f16 TRUE)
                endif()
                if(dline MATCHES "v_cvt_pk_bf16_f32")
                    set(has_cvt_bf16 TRUE)
                endif()
                if(dline MATCHES "v_cvt_pk_f16_f32")
                    set(has_cvt_f16 TRUE)
                endif()
            endif()
            if(NOT asm_start_idx EQUAL -1 AND
               (dline MATCHES "[ 	]s_endpgm([ 	]|$)" OR dline MATCHES "${_cold_pat}"))
                set(endpgm_idx ${idx})
            endif()
        endif()
        set(prev_dline "${dline}")
        math(EXPR idx "${idx} + 1")
    endforeach()

    if(asm_start_idx LESS 0 OR asm_end_idx LESS 0 OR endpgm_idx LESS 0)
        list(APPEND _local_failures
             "${ARG_LABEL} ASM markers missing (start=${asm_start_idx}, end=${asm_end_idx}, endpgm=${endpgm_idx}) in ${ARG_KERNEL_NAME}")
    else()
        if((ARG_REQUIRE_ENTRY_WSM0 AND NOT has_entry_wsm0) OR
           (ARG_REQUIRE_TDM_LOAD AND NOT has_tdm_load) OR
           (ARG_REQUIRE_TDM_STORE AND NOT has_tdm_store) OR
           (ARG_REQUIRE_ORDERED_LDS_FLUSH AND (NOT has_lds_flush OR NOT has_ordered_lds_flush)) OR
           (ARG_REQUIRE_ENTRY_LDS_FLUSH AND NOT has_entry_lds_flush) OR
           (ARG_REQUIRE_EXIT_LDS_FLUSH AND NOT has_exit_lds_flush) OR
           (ARG_REQUIRE_EXIT_MSB_RESET AND NOT has_exit_msb_reset) OR
           (ARG_FORBID_MSB_OPS AND has_any_msb_op) OR
           (ARG_REQUIRE_GLOBAL_STORE_B128 AND NOT has_global_store_b128))
            list(APPEND _local_failures
                 "${ARG_LABEL} ASM missing/forbidden ops (wsm0=${has_entry_wsm0}, tdm_ld=${has_tdm_load}, tdm_st=${has_tdm_store}, flush=${has_lds_flush}, ordered_flush=${has_ordered_lds_flush}, entry_flush=${has_entry_lds_flush}, exit_flush=${has_exit_lds_flush}, exit_msb0=${has_exit_msb_reset}, any_msb=${has_any_msb_op}, gstore_b128=${has_global_store_b128}) in ${ARG_KERNEL_NAME}")
        endif()
        if(ARG_CHECK_CLUSTER_SYNC)
            if(ARG_IS_HC4 AND (NOT has_csig OR NOT has_cwait))
                list(APPEND _local_failures
                     "${ARG_LABEL} hc4 ASM missing -3 cluster-sync ops (csig=${has_csig}, cwait=${has_cwait}) in ${ARG_KERNEL_NAME}")
            elseif((NOT ARG_IS_HC4) AND (has_csig OR has_cwait))
                list(APPEND _local_failures
                     "${ARG_LABEL} hc1 ASM emitted forbidden -3 cluster-sync ops (csig=${has_csig}, cwait=${has_cwait}) in ${ARG_KERNEL_NAME}")
            endif()
        endif()
        if(ARG_CHECK_DTYPE)
            if(ARG_IS_FP16 AND (NOT has_wmma_f16 OR NOT has_cvt_f16 OR has_wmma_bf16 OR has_cvt_bf16))
                list(APPEND _local_failures
                     "${ARG_LABEL} FP16 ASM dtype op mismatch (f16=${has_wmma_f16}/${has_cvt_f16}, bf16=${has_wmma_bf16}/${has_cvt_bf16}) in ${ARG_KERNEL_NAME}")
            elseif((NOT ARG_IS_FP16) AND (NOT has_wmma_bf16 OR NOT has_cvt_bf16 OR has_wmma_f16 OR has_cvt_f16))
                list(APPEND _local_failures
                     "${ARG_LABEL} BF16 ASM dtype op mismatch (bf16=${has_wmma_bf16}/${has_cvt_bf16}, f16=${has_wmma_f16}/${has_cvt_f16}) in ${ARG_KERNEL_NAME}")
            endif()
        endif()
        if(ARG_REQUIRE_ENTRY_LDS_FLUSH OR ARG_REQUIRE_OUTSIDE_TDM_LOAD_FLUSH)
            # Scan ALL lines outside [asm_start_idx, asm_end_idx] — including out-of-line cold
            # blocks placed after s_endpgm by clang — and require every C++ tensor_load_to_lds
            # to be preceded in the same straight-line basic block by a completed
            # ds_or_b32 + s_wait_dscnt 0 (PLAT-216123).
            set(outside_tdm_loads 0)
            set(outside_tdm_unflushed 0)
            set(blk_flush_pending FALSE)
            set(blk_flush_done FALSE)
            set(idx 0)
            foreach(dline ${dlines})
                if(idx GREATER_EQUAL asm_start_idx AND idx LESS_EQUAL asm_end_idx)
                    set(blk_flush_pending FALSE)
                    set(blk_flush_done FALSE)
                else()
                    if(sym_base GREATER_EQUAL 0 AND dline MATCHES "// ([0-9a-fA-F]+):")
                        math(EXPR _cpc "0x${CMAKE_MATCH_1}")
                        if(DEFINED _bt_${_cpc})
                            set(blk_flush_pending FALSE)
                            set(blk_flush_done FALSE)
                        endif()
                    endif()
                    if(dline MATCHES "ds_or_b32")
                        set(blk_flush_pending TRUE)
                        set(blk_flush_done FALSE)
                    elseif(blk_flush_pending AND
                           dline MATCHES "s_wait_dscnt[ 	]+(0x0+|0)([^0-9a-fA-F]|$)")
                        set(blk_flush_done TRUE)
                        set(blk_flush_pending FALSE)
                    endif()
                    if(dline MATCHES "tensor_load_to_lds")
                        math(EXPR outside_tdm_loads "${outside_tdm_loads} + 1")
                        if(NOT blk_flush_done)
                            math(EXPR outside_tdm_unflushed "${outside_tdm_unflushed} + 1")
                        endif()
                    endif()
                    if(dline MATCHES "[ 	](s_branch|s_cbranch_[a-z0-9_]+|s_setpc_b64|s_swappc_b64|s_endpgm|s_barrier_[a-z0-9_]+)([ 	]|$)")
                        set(blk_flush_pending FALSE)
                        set(blk_flush_done FALSE)
                    endif()
                endif()
                math(EXPR idx "${idx} + 1")
            endforeach()
            if(outside_tdm_unflushed GREATER 0)
                list(APPEND _local_failures
                     "${ARG_LABEL} ASM has ${outside_tdm_unflushed}/${outside_tdm_loads} C++ tensor_load_to_lds without preceding same-block ds_or_b32 + s_wait_dscnt 0 (PLAT-216123) in ${ARG_KERNEL_NAME}")
            endif()
            if(ARG_REQUIRE_OUTSIDE_TDM_LOAD_FLUSH AND outside_tdm_loads EQUAL 0)
                list(APPEND _local_failures
                     "${ARG_LABEL} ASM expected >= 1 pre-ASM C++ tensor_load_to_lds (Wave-0 Q TDM), found 0 in ${ARG_KERNEL_NAME}")
            endif()
        endif()
        if(ARG_CHECK_HIGH_VGPR_LEAKS)
            math(EXPR pre_limit "${asm_start_idx} - ${ARG_PRE_ENTRY_ALLOW_INSNS}")
            set(pre_bad 0)
            set(post_bad 0)
            set(idx 0)
            foreach(dline ${dlines})
                if(idx LESS pre_limit)
                    if(dline MATCHES "s_set_vgpr_msb|v(25[6-9]|2[6-9][0-9]|[3-9][0-9][0-9]|10[0-2][0-9])([^0-9]|$)")
                        math(EXPR pre_bad "${pre_bad} + 1")
                    endif()
                elseif(idx GREATER asm_end_idx AND idx LESS endpgm_idx)
                    if(dline MATCHES "s_set_vgpr_msb|v(25[6-9]|2[6-9][0-9]|[3-9][0-9][0-9]|10[0-2][0-9])([^0-9]|$)")
                        math(EXPR post_bad "${post_bad} + 1")
                    endif()
                endif()
                math(EXPR idx "${idx} + 1")
            endforeach()
            if(pre_bad GREATER 0 OR post_bad GREATER 0)
                list(APPEND _local_failures
                     "${ARG_LABEL} compiler leaked high VGPR (>=v256) or s_set_vgpr_msb outside ASM (pre=${pre_bad}, post=${post_bad}) in ${ARG_KERNEL_NAME}")
            endif()
        endif()
    endif()

    set(${ARG_OUT_FAILURES} "${_local_failures}" PARENT_SCOPE)
endfunction()

# llvm-objdump --offloading writes extracted images next to its input, so work on a copy.
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
get_filename_component(bin_name "${TEST_BINARY}" NAME)
file(COPY "${TEST_BINARY}" DESTINATION "${WORK_DIR}")
execute_process(COMMAND "${LLVM_OBJDUMP}" --offloading "${WORK_DIR}/${bin_name}"
                WORKING_DIRECTORY "${WORK_DIR}"
                RESULT_VARIABLE rc
                OUTPUT_QUIET)
if(NOT rc EQUAL 0)
    _fail_resource_check("llvm-objdump --offloading failed (${rc}) on ${TEST_BINARY}")
endif()

file(GLOB code_objects "${WORK_DIR}/${bin_name}.*gfx125*")
if(NOT code_objects)
    _fail_resource_check("no gfx125x code object found in ${TEST_BINARY}")
endif()

set(num_kernels 0)
set(num_o1_kernels 0)
set(num_o2_kernels 0)
set(num_o3_kernels 0)
set(num_d128_512_kernels 0)
set(num_m128n256_asm_kernels 0)
set(num_m128n128_asm_kernels 0)
set(num_bp_m256n64_asm_kernels 0)
set(num_bp_m128n64_asm_kernels 0)
set(failures "")
foreach(co ${code_objects})
    execute_process(COMMAND "${LLVM_READELF}" --notes "${co}"
                    RESULT_VARIABLE rc
                    OUTPUT_VARIABLE notes)
    if(NOT rc EQUAL 0)
        _fail_resource_check("llvm-readelf --notes failed (${rc}) on ${co}")
    endif()
    string(REPLACE "\n" ";" lines "${notes}")
    # Kernel metadata keys are sorted alphabetically, so .group_segment_fixed_size precedes .name
    # while .private_segment_fixed_size, .sgpr_spill_count, .vgpr_count, and .vgpr_spill_count
    # follow .name. Buffer .group_segment_fixed_size per kernel and validate once .name identifies
    # the kernel.
    set(name "")
    set(is_sched FALSE)
    set(is_m128n256_asm FALSE)
    set(is_m128n128_asm FALSE)
    set(is_bp_m256n64_asm FALSE)
    set(is_bp_m128n64_asm FALSE)
    set(vgpr_limit 1024)
    set(pending_lds -1)
    set(m128n256_asm_names "")
    set(m128n128_asm_names "")
    set(bp_m256n64_asm_names "")
    set(bp_m128n64_asm_names "")
    foreach(line ${lines})
        if(line MATCHES "^[ ]+\\.group_segment_fixed_size:[ ]+([0-9]+)")
            set(pending_lds "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^[ ]+\\.name:[ ]+([^ ]+)")
            set(name "${CMAKE_MATCH_1}")
            set(is_sched FALSE)
            set(is_m128n256_asm FALSE)
            set(is_m128n128_asm FALSE)
            set(is_bp_m256n64_asm FALSE)
            set(is_bp_m128n64_asm FALSE)
            set(vgpr_limit 1024)
            if((name MATCHES "31BlockFmhaPipelineQRKSVSTdmSchedI" OR
                name MATCHES "29BlockFmhaPipelineQRKSVSTdmAsmI") AND
               NOT name MATCHES "GroupWgpL2KernelProbe")
                set(is_sched TRUE)
                math(EXPR num_kernels "${num_kernels} + 1")
                # Occupancy is encoded in kentry<MinBlockPerCu, ...> (or kentry<gfx125_t, ...>)
                # after the 1-based tile class: Li1E = o1 (<=1024), Li2E = o2 (<=512), Li3E = o3 (<=336).
                if(name MATCHES "6kentry(INS_8gfx125_tE|I)Li3EN")
                    set(vgpr_limit 336)
                    math(EXPR num_o3_kernels "${num_o3_kernels} + 1")
                elseif(name MATCHES "6kentry(INS_8gfx125_tE|I)Li2EN")
                    set(vgpr_limit 512)
                    math(EXPR num_o2_kernels "${num_o2_kernels} + 1")
                    if(name MATCHES "29BlockFmhaPipelineQRKSVSTdmAsmI" AND
                       name MATCHES "sequenceIJLi128ELi128ELi32ELi128ELi32ELi128EEE")
                        set(is_m128n128_asm TRUE)
                        if(NOT pending_lds EQUAL 145408)
                            list(APPEND failures
                                 ".group_segment_fixed_size = ${pending_lds} != 145408 in ${name}")
                        endif()
                        math(EXPR num_m128n128_asm_kernels "${num_m128n128_asm_kernels} + 1")
                        list(APPEND m128n128_asm_names "${name}")
                    endif()
                elseif(name MATCHES "6kentry(INS_8gfx125_tE|I)Li1EN")
                    math(EXPR num_o1_kernels "${num_o1_kernels} + 1")
                    # Co-resident 140 KiB D128 {128,64}x128 tiles launch at kBlockPerCu = 1 but
                    # pair two workgroups per CU (GroupWgpL2 / 2-WG residency), requiring <= 512
                    # VGPRs per wave on gfx125x (1,024 VGPRs/SIMD); 8-wave D128 256x128 also
                    # places 2 waves/SIMD within one workgroup (<= 512 VGPRs/wave).
                    if(name MATCHES "sequenceIJLi(256|128|64)ELi128ELi32ELi128ELi32ELi128EEE")
                        set(vgpr_limit 512)
                        math(EXPR num_d128_512_kernels "${num_d128_512_kernels} + 1")
                    elseif(name MATCHES "29BlockFmhaPipelineQRKSVSTdmAsmI" AND
                           name MATCHES "sequenceIJLi128ELi256ELi32ELi128ELi32ELi128EEE")
                        set(vgpr_limit 1024)
                        set(is_m128n256_asm TRUE)
                        if(NOT pending_lds EQUAL 323584)
                            list(APPEND failures
                                 ".group_segment_fixed_size = ${pending_lds} != 323584 in ${name}")
                        endif()
                        math(EXPR num_m128n256_asm_kernels "${num_m128n256_asm_kernels} + 1")
                        list(APPEND m128n256_asm_names "${name}")
                    else()
                        set(vgpr_limit 1024)
                    endif()
                else()
                    list(APPEND failures
                         "unrecognized kentry occupancy mangling in ${name}")
                endif()
            elseif(name MATCHES "51BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTileI" AND
                   NOT name MATCHES "GroupWgpL2KernelProbe")
                # Match only the P64 BF16 vLLM 2D plain-mode (!sink, NO_BIAS, !softcap, !LSE,
                # !KvSplits_==2) page-tile kernels that dispatch into the gfx1250 inline-ASM
                # mainloops; ps128/non-vLLM/feature-enabled b128x64 instances stay on the C++ path.
                set(_bp_asm_traits_pat
                    "Lb0ELi64ENS_26TileFmhaBatchPrefillTraitsILb1ELb1ELb0ELb0ELb0ELNS_22BlockAttentionBiasEnumE0ELb0ELb0ELb0ELNS_28BlockAttentionQuantScaleEnumE0ELi(n1|[0-9]+)ELb0ELb0ELi64ELNS_37BlockAttentionKVCacheMemoryLayoutEnumE[01]ELNS_36BlockAttentionKVCacheLookupTableEnumE0E")
                if(name MATCHES "36BlockFmhaBatchPrefillPipelineProblemIDF16bDF16bDF16b" AND
                   name MATCHES "DF16bNS_13TileFmhaShapeI" AND
                   name MATCHES "${_bp_asm_traits_pat}")
                    if(name MATCHES "6kentry(INS_8gfx125_tE|I)Li2EN" AND
                       name MATCHES "sequenceIJLi256ELi64ELi32ELi64ELi32ELi64EEE")
                        set(is_bp_m256n64_asm TRUE)
                        set(vgpr_limit 512)
                        math(EXPR num_bp_m256n64_asm_kernels "${num_bp_m256n64_asm_kernels} + 1")
                        list(APPEND bp_m256n64_asm_names "${name}")
                    elseif(name MATCHES "6kentry(INS_8gfx125_tE|I)Li4EN" AND
                           name MATCHES "sequenceIJLi128ELi64ELi32ELi64ELi32ELi64EEE")
                        set(is_bp_m128n64_asm TRUE)
                        set(vgpr_limit 256)
                        math(EXPR num_bp_m128n64_asm_kernels "${num_bp_m128n64_asm_kernels} + 1")
                        list(APPEND bp_m128n64_asm_names "${name}")
                    endif()
                endif()
            endif()
            set(pending_lds -1)
        elseif((is_sched OR is_bp_m256n64_asm OR is_bp_m128n64_asm) AND
               line MATCHES "^[ ]+\\.(private_segment_fixed_size|vgpr_spill_count):[ ]+([0-9]+)")
            if(NOT CMAKE_MATCH_2 EQUAL 0)
                list(APPEND failures "${CMAKE_MATCH_1} = ${CMAKE_MATCH_2} in ${name}")
            endif()
        elseif((is_m128n256_asm OR is_m128n128_asm OR is_bp_m256n64_asm OR is_bp_m128n64_asm) AND
               line MATCHES "^[ ]+\\.(sgpr_spill_count):[ ]+([0-9]+)")
            if(NOT CMAKE_MATCH_2 EQUAL 0)
                list(APPEND failures "${CMAKE_MATCH_1} = ${CMAKE_MATCH_2} in ${name}")
            endif()
        elseif((is_sched OR is_bp_m256n64_asm OR is_bp_m128n64_asm) AND
               line MATCHES "^[ ]+\\.vgpr_count:[ ]+([0-9]+)")
            if(CMAKE_MATCH_1 GREATER vgpr_limit)
                list(APPEND failures
                     ".vgpr_count = ${CMAKE_MATCH_1} > ${vgpr_limit} in ${name}")
            elseif(is_m128n256_asm AND CMAKE_MATCH_1 LESS 1020)
                list(APPEND failures
                     ".vgpr_count = ${CMAKE_MATCH_1} < 1020 (cold 1024-VGPR reservation failed) in ${name}")
            elseif((is_m128n128_asm OR is_bp_m256n64_asm) AND CMAKE_MATCH_1 LESS 508)
                list(APPEND failures
                     ".vgpr_count = ${CMAKE_MATCH_1} < 508 (cold 512-VGPR reservation failed) in ${name}")
            endif()
        endif()
    endforeach()

    # Build-time ISA safety gate for M128xN256 hybrid inline-ASM kernels (BF16/FP16, hc4/hc1):
    # verify entry/exit sentinels, WSM=0, TDM load/store + ordered LDS flush, cluster-sync
    # presence/absence, dtype-matching WMMA/CVT ops, and zero compiler high-VGPR leaks outside ASM.
    foreach(asm_kname ${m128n256_asm_names})
        set(_hc4_arg "")
        if(asm_kname MATCHES "35BlockFmhaPipelineQRKSVSTdmAsmPolicyI[^ ]+Li4EEE")
            set(_hc4_arg IS_HC4)
        elseif(NOT asm_kname MATCHES "35BlockFmhaPipelineQRKSVSTdmAsmPolicyI[^ ]+Li1EEE")
            list(APPEND failures "M128xN256 ASM unrecognized HeadCluster mangling in ${asm_kname}")
        endif()
        set(_fp16_arg "")
        if(asm_kname MATCHES "24BlockFmhaPipelineProblemI(DF16_DF16_DF16_|DhDhDh)")
            set(_fp16_arg IS_FP16)
        elseif(NOT asm_kname MATCHES "24BlockFmhaPipelineProblemIDF16bDF16bDF16b")
            list(APPEND failures "M128xN256 ASM unrecognized dtype mangling in ${asm_kname}")
        endif()
        check_gfx1250_asm_kernel_isa(
            CODE_OBJECT "${co}"
            KERNEL_NAME "${asm_kname}"
            LABEL "M128xN256"
            SENTINEL_SGPR "s74"
            PRE_ENTRY_ALLOW_INSNS 2
            REQUIRE_TDM_LOAD
            REQUIRE_TDM_STORE
            REQUIRE_ORDERED_LDS_FLUSH
            REQUIRE_ENTRY_WSM0
            REQUIRE_EXIT_MSB_RESET
            CHECK_CLUSTER_SYNC
            ${_hc4_arg}
            CHECK_DTYPE
            ${_fp16_arg}
            CHECK_HIGH_VGPR_LEAKS
            OUT_FAILURES failures)
    endforeach()

    # Build-time ISA safety gate for M128xN128 occ=2 hybrid inline-ASM kernels (BF16/FP16, hc4/hc1):
    # verify entry/exit sentinels, WSM=0, TDM load/store + ordered LDS flush, cluster-sync
    # presence/absence, dtype-matching WMMA/CVT ops, and zero compiler high-VGPR leaks outside ASM.
    foreach(asm_kname ${m128n128_asm_names})
        set(_hc4_arg "")
        if(asm_kname MATCHES "35BlockFmhaPipelineQRKSVSTdmAsmPolicyI[^ ]+Li4EEE")
            set(_hc4_arg IS_HC4)
        elseif(NOT asm_kname MATCHES "35BlockFmhaPipelineQRKSVSTdmAsmPolicyI[^ ]+Li1EEE")
            list(APPEND failures "M128xN128 ASM unrecognized HeadCluster mangling in ${asm_kname}")
        endif()
        set(_fp16_arg "")
        if(asm_kname MATCHES "24BlockFmhaPipelineProblemI(DF16_DF16_DF16_|DhDhDh)")
            set(_fp16_arg IS_FP16)
        elseif(NOT asm_kname MATCHES "24BlockFmhaPipelineProblemIDF16bDF16bDF16b")
            list(APPEND failures "M128xN128 ASM unrecognized dtype mangling in ${asm_kname}")
        endif()
        check_gfx1250_asm_kernel_isa(
            CODE_OBJECT "${co}"
            KERNEL_NAME "${asm_kname}"
            LABEL "M128xN128"
            SENTINEL_SGPR "s82"
            PRE_ENTRY_ALLOW_INSNS 2
            REQUIRE_TDM_LOAD
            REQUIRE_TDM_STORE
            REQUIRE_ORDERED_LDS_FLUSH
            REQUIRE_ENTRY_WSM0
            REQUIRE_EXIT_MSB_RESET
            CHECK_CLUSTER_SYNC
            ${_hc4_arg}
            CHECK_DTYPE
            ${_fp16_arg}
            CHECK_HIGH_VGPR_LEAKS
            OUT_FAILURES failures)
    endforeach()

    # Build-time ISA safety gate for Batch Prefill D64 M256xN64 occ=2 hybrid inline-ASM kernels
    # (default strict online-softmax / nolm, guarded-max, and Q-prescaled variants, unsplit & split).
    foreach(asm_kname ${bp_m256n64_asm_names})
        check_gfx1250_asm_kernel_isa(
            CODE_OBJECT "${co}"
            KERNEL_NAME "${asm_kname}"
            LABEL "BP-M256xN64"
            SENTINEL_SGPR "s58"
            PRE_ENTRY_ALLOW_INSNS 2
            REQUIRE_TDM_LOAD
            REQUIRE_TDM_STORE
            REQUIRE_ORDERED_LDS_FLUSH
            REQUIRE_ENTRY_LDS_FLUSH
            REQUIRE_EXIT_LDS_FLUSH
            REQUIRE_ENTRY_WSM0
            REQUIRE_EXIT_MSB_RESET
            CHECK_CLUSTER_SYNC
            IS_HC4
            CHECK_DTYPE
            CHECK_HIGH_VGPR_LEAKS
            OUT_FAILURES failures)
    endforeach()

    # Build-time ISA safety gate for Batch Prefill D64 M128xN64 occ=4 Bank-0 inline-ASM kernels
    # (<= 256 VGPRs, zero s_set_vgpr_msb, global_store_b128 epilogue, entry/exit PLAT-216123 flush).
    foreach(asm_kname ${bp_m128n64_asm_names})
        check_gfx1250_asm_kernel_isa(
            CODE_OBJECT "${co}"
            KERNEL_NAME "${asm_kname}"
            LABEL "BP-M128xN64"
            SENTINEL_SGPR "s58"
            PRE_ENTRY_ALLOW_INSNS 0
            REQUIRE_TDM_LOAD
            REQUIRE_ENTRY_LDS_FLUSH
            REQUIRE_OUTSIDE_TDM_LOAD_FLUSH
            REQUIRE_EXIT_LDS_FLUSH
            REQUIRE_ENTRY_WSM0
            FORBID_MSB_OPS
            REQUIRE_GLOBAL_STORE_B128
            CHECK_DTYPE
            CHECK_HIGH_VGPR_LEAKS
            OUT_FAILURES failures)
    endforeach()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")

if(num_kernels LESS EXPECTED_MIN_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_KERNELS} BlockFmhaPipelineQRKSVSTdmSched/Asm kernels in ${TEST_BINARY}, found ${num_kernels}")
endif()
if(num_d128_512_kernels LESS EXPECTED_MIN_D128_512_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_D128_512_KERNELS} D128 {256,128,64}x128 512-VGPR BlockFmhaPipelineQRKSVSTdmSched kernels in ${TEST_BINARY}, found ${num_d128_512_kernels}")
endif()
if(num_m128n256_asm_kernels LESS EXPECTED_MIN_M128N256_ASM_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_M128N256_ASM_KERNELS} D128 M128xN256 occ=1 ASM "
        "BlockFmhaPipelineQRKSVSTdmAsm kernels in ${TEST_BINARY}, found ${num_m128n256_asm_kernels}")
endif()
if(num_m128n128_asm_kernels LESS EXPECTED_MIN_M128N128_ASM_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_M128N128_ASM_KERNELS} D128 M128xN128 occ=2 ASM "
        "BlockFmhaPipelineQRKSVSTdmAsm kernels in ${TEST_BINARY}, found ${num_m128n128_asm_kernels}")
endif()
if(num_bp_m256n64_asm_kernels LESS EXPECTED_MIN_BP_M256N64_ASM_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_BP_M256N64_ASM_KERNELS} D64 M256xN64 occ=2 ASM "
        "BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile kernels in ${TEST_BINARY}, "
        "found ${num_bp_m256n64_asm_kernels}")
endif()
if(num_bp_m128n64_asm_kernels LESS EXPECTED_MIN_BP_M128N64_ASM_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_BP_M128N64_ASM_KERNELS} D64 M128xN64 occ=4 ASM "
        "BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile kernels in ${TEST_BINARY}, "
        "found ${num_bp_m128n64_asm_kernels}")
endif()
if(failures)
    string(REPLACE ";" "\n" failures "${failures}")
    _fail_resource_check("qr_tdm_sched kernels violate resource/spill budget:\n${failures}")
endif()
message(STATUS
    "qr_tdm_sched resources (${bin_name}): ${num_kernels} fwd kernels "
    "(o1=${num_o1_kernels} [d128_512=${num_d128_512_kernels}, m128n256_asm=${num_m128n256_asm_kernels}], "
    "o2=${num_o2_kernels} [m128n128_asm=${num_m128n128_asm_kernels}], "
    "o3=${num_o3_kernels}), "
    "bp_asm=(m256n64=${num_bp_m256n64_asm_kernels}, m128n64=${num_bp_m128n64_asm_kernels}), "
    "no scratch, no VGPR spills, within occupancy VGPR limits")
