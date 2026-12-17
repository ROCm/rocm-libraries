// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/asm/AsmVerifierPass.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/HwReg.hpp"
#include "stinkytofu/ir/asm/StinkyAsmDirectives.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/serialization/asm/StinkyAsmEmitter.hpp"

namespace nb = nanobind;
using namespace stinkytofu;

namespace {

[[noreturn]] void fail(size_t itemIndex, const std::string& message) {
    throw nb::value_error(("emit_asm item[" + std::to_string(itemIndex) + "]: " + message).c_str());
}

nb::handle find(const nb::dict& record, const char* key) {
    PyObject* value = PyDict_GetItemString(record.ptr(), key);
    return value ? nb::handle(value) : nb::handle();
}

nb::handle require(const nb::dict& record, const char* key, size_t itemIndex) {
    nb::handle value = find(record, key);
    if (!value.is_valid()) fail(itemIndex, std::string("missing required field '") + key + "'");
    return value;
}

std::string requireString(const nb::dict& record, const char* key, size_t itemIndex) {
    nb::handle value = require(record, key, itemIndex);
    if (!PyUnicode_Check(value.ptr()))
        fail(itemIndex, std::string("field '") + key + "' must be a string");
    return nb::cast<std::string>(value);
}

int64_t requireInteger(nb::handle value, const std::string& field, size_t itemIndex) {
    if (!PyLong_Check(value.ptr()) || PyBool_Check(value.ptr()))
        fail(itemIndex, "field '" + field + "' must be an integer");
    try {
        return nb::cast<int64_t>(value);
    } catch (const nb::cast_error&) {
        fail(itemIndex, "field '" + field + "' is outside the signed 64-bit range");
    }
}

bool optionalBool(const nb::dict& record, const char* key, bool defaultValue, size_t itemIndex) {
    nb::handle value = find(record, key);
    if (!value.is_valid()) return defaultValue;
    if (!PyBool_Check(value.ptr()))
        fail(itemIndex, std::string("field '") + key + "' must be bool");
    return value.ptr() == Py_True;
}

int64_t optionalInteger(const nb::dict& record, const char* key, int64_t defaultValue,
                        size_t itemIndex) {
    nb::handle value = find(record, key);
    return value.is_valid() ? requireInteger(value, key, itemIndex) : defaultValue;
}

std::vector<int> optionalIntegerVector(const nb::dict& record, const char* key,
                                       size_t itemIndex) {
    nb::handle value = find(record, key);
    if (!value.is_valid()) return {};
    if (!PyList_Check(value.ptr()))
        fail(itemIndex, std::string("field '") + key + "' must be a list of integers");
    std::vector<int> result;
    for (nb::handle element : nb::borrow<nb::list>(value)) {
        int64_t parsed = requireInteger(element, key, itemIndex);
        if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max())
            fail(itemIndex, std::string("field '") + key + "' value is outside the int range");
        result.push_back(static_cast<int>(parsed));
    }
    return result;
}

void rejectUnknownKeys(const nb::dict& record, const std::unordered_set<std::string>& allowed,
                       size_t itemIndex) {
    Py_ssize_t pos = 0;
    PyObject* key = nullptr;
    PyObject* value = nullptr;
    while (PyDict_Next(record.ptr(), &pos, &key, &value)) {
        if (!PyUnicode_Check(key)) fail(itemIndex, "record keys must be strings");
        std::string name = nb::cast<std::string>(nb::handle(key));
        if (!allowed.contains(name)) fail(itemIndex, "unknown field '" + name + "'");
    }
}

bool isLabelName(const std::string& name) {
    if (name.empty()) return false;
    auto first = static_cast<unsigned char>(name.front());
    if (!(std::isalpha(first) || name.front() == '_' || name.front() == '.' ||
          name.front() == '$'))
        return false;
    return std::all_of(name.begin() + 1, name.end(), [](char c) {
        auto u = static_cast<unsigned char>(c);
        return std::isalnum(u) || c == '_' || c == '.' || c == '$';
    });
}

bool isSupportedTypedInstruction(const std::string& mnemonic) {
    static const std::unordered_set<std::string> supported = {
        // T00 FMHA typed forms. Packed v_pk_fma_f32/v_pk_mul_f32 remain audited custom words.
        // buffer_atomic_add_f32 is accepted only in its ::noret form (see selectForm).
        "buffer_atomic_add_f32", "buffer_load_b128", "buffer_load_b32", "buffer_store_b128",
        "buffer_store_b32", "buffer_store_b64", "ds_load_b128", "ds_load_tr16_b128",
        "ds_store_b128", "ds_store_b32", "flat_load_b32", "flat_store_b32", "global_load_b128",
        "global_load_b32", "global_prefetch_b8", "global_store_b128", "global_store_b16",
        "global_store_b32", "global_store_d16_hi_b16", "s_abs_i32", "s_add_co_ci_u32",
        "s_add_co_i32", "s_add_co_u32", "s_add_i32", "s_add_nc_u64", "s_add_u32", "s_addk_co_i32",
        "s_and_b32", "s_and_b64", "s_and_saveexec_b32", "s_andn2_b32", "s_ashr_i32", "s_ashr_i64",
        "s_barrier_signal", "s_barrier_wait", "s_bfe_i64", "s_bfe_u32", "s_bitcmp1_b32",
        "s_bitset0_b32", "s_bitset1_b32", "s_brev_b32", "s_clause", "s_cmp_eq_i32", "s_cmp_eq_u32",
        "s_cmp_ge_i32", "s_cmp_ge_u32", "s_cmp_gt_u32", "s_cmp_le_i32", "s_cmp_lg_u32",
        "s_cmp_lg_u64", "s_cmp_lt_i32", "s_cmp_lt_u32", "s_code_end", "s_cselect_b32",
        "s_cvt_f32_u32", "s_cvt_u32_f32", "s_endpgm", "s_getpc_b64", "s_load_b128", "s_load_b256",
        "s_load_b32", "s_load_b512", "s_load_b64", "s_load_b96", "s_lshl2_add_u32",
        "s_lshl4_add_u32", "s_lshl_b32", "s_lshr_b32", "s_lshr_b64", "s_max_i32", "s_max_u32",
        "s_min_i32", "s_min_u32", "s_mov_b32", "s_movk_i32", "s_mul_f32", "s_mul_hi_u32",
        "s_mul_i32", "s_mul_u64", "s_mulk_i32", "s_nop", "s_not_b32", "s_or_b32", "s_or_b64",
        "s_pack_ll_b32_b16", "s_prefetch_inst", "s_setprio", "s_setreg_IMM32_b32", "s_sub_co_i32",
        "s_sub_i32", "s_sub_u32", "s_version", "s_wait_alu", "s_wait_dscnt", "s_wait_idle",
        "s_wait_kmcnt", "s_wait_loadcnt", "s_wait_storecnt", "s_wait_tensorcnt", "s_waitcnt",
        "s_xor_b32", "tensor_load_to_lds", "tensor_store_from_lds", "v_add3_u32", "v_add_co_ci_u32",
        "v_add_co_u32", "v_add_f32", "v_add_lshl_u32", "v_add_nc_i32", "v_add_nc_u32",
        "v_add_nc_u64", "v_and_b32", "v_and_or_b32", "v_ashrrev_i32", "v_bfe_u32", "v_bfrev_b32",
        "v_cmp_eq_f32", "v_cmp_eq_u64", "v_cmp_ge_i64", "v_cmp_gt_f32", "v_cmp_gt_i32",
        "v_cmp_gt_i64", "v_cmp_gt_u32", "v_cmp_le_i32", "v_cmp_le_i64", "v_cmp_le_u32",
        "v_cmp_lt_f32", "v_cmp_lt_i32", "v_cmp_lt_i64", "v_cmp_lt_u32", "v_cmp_ne_u32",
        "v_cmp_ne_u64", "v_cmpx_gt_i32", "v_cndmask_b32", "v_cvt_f32_bf16", "v_cvt_f32_i32",
        "v_cvt_f32_u32", "v_cvt_pk_bf16_f32", "v_cvt_scalef32_pk8_fp8_f32", "v_cvt_u32_f32",
        "v_div_fixup_f32", "v_div_fmas_f32", "v_div_scale_f32", "v_exp_f32", "v_fma_f32",
        "v_fmac_f32", "v_ldexp_f32", "v_log_f32", "v_lshl_add_u64", "v_lshl_or_b32",
        "v_lshlrev_b32", "v_lshlrev_b64", "v_lshrrev_b32", "v_mad_co_u64_u32", "v_mad_nc_i64_i32",
        "v_mad_nc_u64_u32", "v_mad_u32", "v_mad_u32_u24", "v_max3_num_f32", "v_max_i32",
        "v_max_num_f32", "v_mbcnt_lo_u32_b32", "v_med3_i32", "v_min_i32", "v_mov_b32", "v_mov_b64",
        "v_mul_f32", "v_mul_hi_u32", "v_mul_i32_i24", "v_mul_lo_u32", "v_mul_u32_u24", "v_mul_u64",
        "v_nop", "v_or_b32", "v_perm_b32", "v_permlane16_swap_b32", "v_permlanex16_b32",
        "v_pk_add_f32", "v_pk_mul_f32", "v_rcp_f32", "v_rcp_iflag_f32", "v_readfirstlane_b32",
        "v_readlane_b32", "v_s_rcp_f32", "v_sub_f32", "v_sub_nc_i32", "v_sub_u32",
        "v_subrev_co_ci_u32", "v_subrev_f32", "v_subrev_nc_u32", "v_swap_b32", "v_tanh_f32",
        "v_wmma_f32_16x16x32_bf16", "v_wmma_f32_16x16x64_fp8_fp8", "v_writelane_b32", "v_xad_u32",
        "v_xor3_b32", "v_xor_b32",
        // Structural records selected by the target lowering.
        "s_branch", "s_cbranch_execnz", "s_cbranch_execz", "s_cbranch_scc0",
        "s_cbranch_scc1", "s_cbranch_vccnz", "s_cbranch_vccz", "s_set_vgpr_msb",
    };
    return supported.contains(mnemonic);
}

std::vector<StinkyRegister> parseOperands(const nb::dict& record, const char* key,
                                          size_t itemIndex) {
    nb::handle value = find(record, key);
    if (!value.is_valid()) return {};
    if (!PyList_Check(value.ptr()))
        fail(itemIndex, std::string("field '") + key + "' must be a list of Register values");

    std::vector<StinkyRegister> result;
    nb::list values = nb::borrow<nb::list>(value);
    result.reserve(values.size());
    size_t operandIndex = 0;
    for (nb::handle operand : values) {
        if (!nb::isinstance<StinkyRegister>(operand)) {
            fail(itemIndex, std::string("field '") + key + "'[" +
                                std::to_string(operandIndex) + "] must be a Register");
        }
        result.push_back(nb::cast<StinkyRegister>(operand));
        ++operandIndex;
    }
    return result;
}

// gfx1250 SMEM instructions encode a signed 24-bit immediate offset (IOFFSET).
constexpr int64_t kMinSmemOffset = -(int64_t{1} << 23);
constexpr int64_t kMaxSmemOffset = (int64_t{1} << 23) - 1;
// gfx1250 buffer instructions encode an unsigned 23-bit immediate offset.
constexpr int64_t kMaxMubufOffset = (int64_t{1} << 23) - 1;
// gfx1250 global instructions encode a signed 24-bit immediate offset; the bridge accepts its
// nonnegative half.
constexpr int64_t kMaxGlobalOffset = (int64_t{1} << 23) - 1;

// Global stores that take either address form: a 32-bit vaddr offset from an SGPR-pair saddr,
// or a 64-bit vaddr with saddr 'off'. Their descriptor names the 64-bit vaddr; the width
// validateOperands checks follows saddr.
bool takesSaddrOrOff(std::string_view mnemonic) {
    return mnemonic == "global_store_b16" || mnemonic == "global_store_b32" ||
           mnemonic == "global_store_d16_hi_b16";
}

// Tensor transfers whose descriptor groups 2 and 3 are optional: two groups describe a tensor
// of up to two dimensions, four groups a larger one.
bool hasOptionalTensorGroups(std::string_view mnemonic) {
    return mnemonic == "tensor_load_to_lds" || mnemonic == "tensor_store_from_lds";
}

bool isMubufInstruction(const StinkyInstruction& inst) {
    return inst.is(IF_MUBUFLoad) || inst.is(IF_MUBUFStore) || inst.is(IF_MUBUFAtomic);
}

void addModifiers(StinkyInstruction& inst, const nb::dict& record, size_t itemIndex) {
    // Typed MUBUF instructions always carry a VGPR vaddr, so they need the offen addressing
    // mode; without the modifier the emitter would print a line that does not assemble.
    const bool requiresMubuf = isMubufInstruction(inst);
    const std::string missingMubuf = std::string("MUBUF instruction '") +
                                     inst.getHwInstDesc()->mnemonic +
                                     "' requires modifier 'mubuf' with offen=True";
    nb::handle value = find(record, "modifiers");
    if (!value.is_valid()) {
        if (requiresMubuf) fail(itemIndex, missingMubuf);
        return;
    }
    if (!PyDict_Check(value.ptr())) fail(itemIndex, "field 'modifiers' must be a dict");
    nb::dict modifiers = nb::borrow<nb::dict>(value);
    rejectUnknownKeys(modifiers,
                      {"ds", "global", "mubuf", "smem", "vop3", "vop3p", "mfma", "swaitcnt",
                       "swaittensorcnt", "waitalu"},
                      itemIndex);
    if (requiresMubuf && !find(modifiers, "mubuf").is_valid()) fail(itemIndex, missingMubuf);

    if (nb::handle dsValue = find(modifiers, "ds"); dsValue.is_valid()) {
        if (!(inst.is(IF_DSRead) || inst.is(IF_DSStore) || inst.is(IF_DSAtomic)))
            fail(itemIndex, "modifier 'ds' is only valid on DS instructions");
        if (!PyDict_Check(dsValue.ptr())) fail(itemIndex, "modifier 'ds' must be a dict");
        nb::dict ds = nb::borrow<nb::dict>(dsValue);
        rejectUnknownKeys(ds, {"na", "offset", "offset0", "offset1", "gds"}, itemIndex);

        int64_t na = optionalInteger(ds, "na", 1, itemIndex);
        int64_t offset = optionalInteger(ds, "offset", 0, itemIndex);
        int64_t offset0 = optionalInteger(ds, "offset0", 0, itemIndex);
        int64_t offset1 = optionalInteger(ds, "offset1", 0, itemIndex);
        if (na < 1 || na > 2) fail(itemIndex, "DS modifier 'na' must be 1 or 2");
        if (offset < 0 || offset > 65535)
            fail(itemIndex, "DS modifier 'offset' must be in [0, 65535]");
        if (offset0 < 0 || offset0 > 255 || offset1 < 0 || offset1 > 255)
            fail(itemIndex, "DS modifier offset0/offset1 must be in [0, 255]");
        if (na == 1 && (offset0 != 0 || offset1 != 0))
            fail(itemIndex, "DS modifier offset0/offset1 require na=2");
        if (optionalBool(ds, "gds", false, itemIndex))
            fail(itemIndex, "DS modifier gds=True is unsupported on the gfx1250 bridge");
        inst.addModifier(DSModifiers(static_cast<int>(na), static_cast<int>(offset),
                                     static_cast<int>(offset0), static_cast<int>(offset1),
                                     false));
    }

    if (nb::handle value = find(modifiers, "vop3"); value.is_valid()) {
        // Output modifiers live in the VOP3 encoding; only the audited promoted v_exp_f32 takes
        // them, and only clamp (omod is not printed by the emitter).
        if (std::string_view(inst.getHwInstDesc()->mnemonic) != "v_exp_f32_e64")
            fail(itemIndex, "modifier 'vop3' is only valid on the VOP3 form of v_exp_f32");
        if (!PyDict_Check(value.ptr())) fail(itemIndex, "modifier 'vop3' must be a dict");
        nb::dict data = nb::borrow<nb::dict>(value);
        rejectUnknownKeys(data, {"clamp"}, itemIndex);
        VOP3Modifiers modifier;
        modifier.clamp = optionalBool(data, "clamp", false, itemIndex);
        inst.addModifier(modifier);
    }

    if (nb::handle value = find(modifiers, "vop3p"); value.is_valid()) {
        if (!PyDict_Check(value.ptr())) fail(itemIndex, "modifier 'vop3p' must be a dict");
        if (inst.getHwInstDesc()->microcode != MicrocodeFormat::MC_VOP3P)
            fail(itemIndex, "modifier 'vop3p' is only valid on VOP3P instructions");
        nb::dict data = nb::borrow<nb::dict>(value);
        rejectUnknownKeys(data, {"op_sel", "op_sel_hi", "byte_sel"}, itemIndex);
        auto opSel = optionalIntegerVector(data, "op_sel", itemIndex);
        auto opSelHi = optionalIntegerVector(data, "op_sel_hi", itemIndex);
        auto byteSel = optionalIntegerVector(data, "byte_sel", itemIndex);
        for (const auto* pair : {&opSel, &opSelHi, &byteSel})
            if (std::any_of(pair->begin(), pair->end(), [](int bit) { return bit != 0 && bit != 1; }))
                fail(itemIndex, "VOP3P selector fields must contain only 0 or 1");
        inst.addModifier(VOP3PModifiers(opSel, opSelHi, byteSel));
    }

    if (nb::handle value = find(modifiers, "mfma"); value.is_valid()) {
        if (std::string_view(inst.getHwInstDesc()->mnemonic) !=
            "v_wmma_f32_16x16x32_bf16")
            fail(itemIndex,
                 "modifier 'mfma' is only valid on v_wmma_f32_16x16x32_bf16");
        if (!PyDict_Check(value.ptr())) fail(itemIndex, "modifier 'mfma' must be a dict");
        nb::dict data = nb::borrow<nb::dict>(value);
        rejectUnknownKeys(data, {"neg", "reuse_a", "reuse_b"}, itemIndex);
        MFMAModifiers modifier;
        if (optionalBool(data, "neg", false, itemIndex)) {
            modifier.negBits.negLo = {1, 1, 0};
            modifier.negBits.numSrcs = 2;
        }
        modifier.reuseA = optionalBool(data, "reuse_a", false, itemIndex);
        modifier.reuseB = optionalBool(data, "reuse_b", false, itemIndex);
        inst.addModifier(modifier);
    }

    if (nb::handle value = find(modifiers, "smem"); value.is_valid()) {
        const std::string_view mnemonic(inst.getHwInstDesc()->mnemonic);
        if (mnemonic != "s_load_b32" && mnemonic != "s_load_b64" && mnemonic != "s_load_b96" &&
            mnemonic != "s_load_b128" && mnemonic != "s_load_b256" && mnemonic != "s_load_b512")
            fail(itemIndex, "modifier 'smem' is only valid on s_load_b32/b64/b96/b128/b256/b512");
        if (!PyDict_Check(value.ptr())) fail(itemIndex, "modifier 'smem' must be a dict");
        nb::dict data = nb::borrow<nb::dict>(value);
        // The wider loads were added for gfx12 code, whose cache policy has no glc; their
        // immediate offset is the signed 24-bit IOFFSET field.
        const bool gfx12Load = mnemonic != "s_load_b32" && mnemonic != "s_load_b64";
        if (gfx12Load)
            rejectUnknownKeys(data, {"nv", "offset"}, itemIndex);
        else
            rejectUnknownKeys(data, {"glc", "nv", "offset"}, itemIndex);
        int64_t offset = optionalInteger(data, "offset", 0, itemIndex);
        if (gfx12Load && (offset < kMinSmemOffset || offset > kMaxSmemOffset))
            fail(itemIndex, "SMEM modifier 'offset' must be in [-8388608, 8388607]");
        if (offset < std::numeric_limits<int>::min() || offset > std::numeric_limits<int>::max())
            fail(itemIndex, "SMEM modifier 'offset' is outside the int range");
        inst.addModifier(SMEMModifiers(optionalBool(data, "glc", false, itemIndex),
                                       optionalBool(data, "nv", false, itemIndex),
                                       static_cast<int>(offset)));
    }

    if (nb::handle value = find(modifiers, "mubuf"); value.is_valid()) {
        if (!requiresMubuf) fail(itemIndex, "modifier 'mubuf' is only valid on MUBUF instructions");
        if (!PyDict_Check(value.ptr())) fail(itemIndex, "modifier 'mubuf' must be a dict");
        nb::dict data = nb::borrow<nb::dict>(value);
        rejectUnknownKeys(data, {"offen", "offset", "scope"}, itemIndex);
        // The emitter prints the offset together with offen, and the typed form always
        // carries a VGPR vaddr, so the offen (VGPR byte offset) addressing mode is required.
        if (!optionalBool(data, "offen", false, itemIndex))
            fail(itemIndex, "MUBUF modifier 'offen' must be True");
        int64_t offset = optionalInteger(data, "offset", 0, itemIndex);
        if (offset < 0 || offset > kMaxMubufOffset)
            fail(itemIndex, "MUBUF modifier 'offset' must be in [0, 8388607]");
        std::string scope = find(data, "scope").is_valid()
                                ? requireString(data, "scope", itemIndex)
                                : "SCOPE_NONE";
        MUBUFScope parsedScope = parseMUBUFScope(scope);
        if (scope != "SCOPE_NONE" && parsedScope == MUBUFScope::SCOPE_NONE)
            fail(itemIndex, "unknown MUBUF scope '" + scope + "'");
        inst.addModifier(MUBUFModifiers(/*offen=*/true, static_cast<int>(offset), /*glc=*/false,
                                        /*slc=*/false, /*nt=*/false, /*lds=*/false,
                                        /*isStore=*/inst.is(IF_MUBUFStore),
                                        /*hasGLCModifier=*/false,
                                        /*hasSC0Modifier=*/false, parsedScope));
    }

    if (nb::handle value = find(modifiers, "global"); value.is_valid()) {
        const std::string_view mnemonic(inst.getHwInstDesc()->mnemonic);
        const bool loadOrStore = mnemonic == "global_load_b32" || mnemonic == "global_load_b128" ||
                                 mnemonic == "global_store_b128" || takesSaddrOrOff(mnemonic);
        if (mnemonic != "global_prefetch_b8" && !loadOrStore)
            fail(itemIndex,
                 "modifier 'global' is only valid on global_prefetch_b8 and the typed global "
                 "loads and stores");
        if (!PyDict_Check(value.ptr())) fail(itemIndex, "modifier 'global' must be a dict");
        nb::dict data = nb::borrow<nb::dict>(value);
        // The loads and stores take only the immediate offset.
        if (loadOrStore)
            rejectUnknownKeys(data, {"offset"}, itemIndex);
        else
            rejectUnknownKeys(data, {"offset", "scope", "temporal_hint"}, itemIndex);
        int64_t offset = optionalInteger(data, "offset", 0, itemIndex);
        if (offset < 0 || offset > std::numeric_limits<int>::max())
            fail(itemIndex, "GLOBAL modifier 'offset' must be a nonnegative int");
        // The instruction field is a signed 24-bit byte offset.
        if (loadOrStore && offset > kMaxGlobalOffset)
            fail(itemIndex, "GLOBAL load/store modifier 'offset' must be in [0, 8388607]");
        std::string scope = find(data, "scope").is_valid()
                                ? requireString(data, "scope", itemIndex)
                                : "SCOPE_NONE";
        std::string hint = find(data, "temporal_hint").is_valid()
                               ? requireString(data, "temporal_hint", itemIndex)
                               : "TH_NONE";
        MUBUFScope parsedScope = parseMUBUFScope(scope);
        TemporalHint parsedHint = parseTemporalHint(hint);
        if (scope != "SCOPE_NONE" && parsedScope == MUBUFScope::SCOPE_NONE)
            fail(itemIndex, "unknown GLOBAL scope '" + scope + "'");
        if (hint != "TH_NONE" && parsedHint == TemporalHint::TH_NONE)
            fail(itemIndex, "unknown GLOBAL temporal_hint '" + hint + "'");
        inst.addModifier(GLOBALModifiers(static_cast<int>(offset), parsedHint, parsedScope));
    }

    if (nb::handle value = find(modifiers, "swaitcnt"); value.is_valid()) {
        if (std::string_view(inst.getHwInstDesc()->mnemonic) != "s_waitcnt")
            fail(itemIndex, "modifier 'swaitcnt' is only valid on s_waitcnt");
        if (!PyDict_Check(value.ptr())) fail(itemIndex, "modifier 'swaitcnt' must be a dict");
        nb::dict data = nb::borrow<nb::dict>(value);
        rejectUnknownKeys(data, {"vlcnt", "vscnt", "dscnt", "kmcnt", "wait_all"}, itemIndex);
        if (optionalBool(data, "wait_all", false, itemIndex))
            inst.addModifier(SWaitCntData(0, 0, -1, 0, 0));
        else
            inst.addModifier(SWaitCntData(optionalInteger(data, "vlcnt", -1, itemIndex),
                                          optionalInteger(data, "vscnt", -1, itemIndex), -1,
                                          optionalInteger(data, "dscnt", -1, itemIndex),
                                          optionalInteger(data, "kmcnt", -1, itemIndex)));
    }

    if (nb::handle value = find(modifiers, "swaittensorcnt"); value.is_valid()) {
        if (std::string_view(inst.getHwInstDesc()->mnemonic) != "s_wait_tensorcnt")
            fail(itemIndex,
                 "modifier 'swaittensorcnt' is only valid on s_wait_tensorcnt");
        if (!PyDict_Check(value.ptr()))
            fail(itemIndex, "modifier 'swaittensorcnt' must be a dict");
        nb::dict data = nb::borrow<nb::dict>(value);
        rejectUnknownKeys(data, {"value"}, itemIndex);
        int64_t count = optionalInteger(data, "value", -1, itemIndex);
        if (count < -1 || count > 127)
            fail(itemIndex, "S_WAIT_TENSORCNT value must be in [-1, 127]");
        inst.addModifier(SWaitTensorCntData(static_cast<int8_t>(count)));
    }

    if (nb::handle value = find(modifiers, "waitalu"); value.is_valid()) {
        if (std::string_view(inst.getHwInstDesc()->mnemonic) != "s_wait_alu")
            fail(itemIndex, "modifier 'waitalu' is only valid on s_wait_alu");
        if (!PyDict_Check(value.ptr())) fail(itemIndex, "modifier 'waitalu' must be a dict");
        nb::dict data = nb::borrow<nb::dict>(value);
        rejectUnknownKeys(data,
                          {"va_vdst", "va_sdst", "va_ssrc", "hold_cnt", "vm_vsrc",
                           "va_vcc", "sa_sdst"},
                          itemIndex);
        int64_t vaVdst = optionalInteger(data, "va_vdst", -1, itemIndex);
        int64_t vaSdst = optionalInteger(data, "va_sdst", -1, itemIndex);
        int64_t vaSsrc = optionalInteger(data, "va_ssrc", -1, itemIndex);
        int64_t holdCnt = optionalInteger(data, "hold_cnt", -1, itemIndex);
        int64_t vmVsrc = optionalInteger(data, "vm_vsrc", -1, itemIndex);
        int64_t vaVcc = optionalInteger(data, "va_vcc", -1, itemIndex);
        int64_t saSdst = optionalInteger(data, "sa_sdst", -1, itemIndex);
        auto inRange = [](int64_t value, int64_t maximum) {
            return value == -1 || (value >= 0 && value <= maximum);
        };
        if (!inRange(vaVdst, 15) || !inRange(vaSdst, 7) || !inRange(vmVsrc, 7) ||
            !inRange(vaSsrc, 1) || !inRange(holdCnt, 1) || !inRange(vaVcc, 1) ||
            !inRange(saSdst, 1))
            fail(itemIndex, "S_WAIT_ALU modifier field is outside its hardware range");
        inst.addModifier(SWaitAluData(vaVdst, vaSdst, vaSsrc, holdCnt, vmVsrc, vaVcc, saSdst));
    }
}

bool hasLabelField(const HwInstDesc& desc) {
    return std::any_of(desc.operandFields.begin(), desc.operandFields.end(),
                       [](const HwInstDesc::OperandFieldDesc& field) {
                           return field.fieldType == FieldType::label;
                       });
}

// The operations a "dual" record may pair as the X and Y halves of a VOPD/VOPD3 instruction.
// They are defined only as VOPD_COMPONENT descriptors and are never emitted alone.
bool isVopdComponent(const std::string& mnemonic) {
    static const std::unordered_set<std::string> components = {
        "v_dual_add_f32",     "v_dual_add_nc_u32",  "v_dual_ashrrev_i32", "v_dual_bitop2_b32",
        "v_dual_cndmask_b32", "v_dual_fma_f32",     "v_dual_fmac_f32",    "v_dual_lshlrev_b32",
        "v_dual_lshrrev_b32", "v_dual_max_num_f32", "v_dual_mov_b32",     "v_dual_mul_f32",
        "v_dual_sub_f32",     "v_dual_sub_nc_u32",
    };
    return components.contains(mnemonic);
}

bool isVccLo(const StinkyRegister& operand) {
    return operand.dataType == StinkyRegister::Type::Register &&
           (operand.reg.type == RegType::VCC_LO || operand.reg.type == RegType::VCC);
}

enum class SelectedForm { Primary, Promoted, NoReturn, FourGroups };

// MUBUF atomics are defined with vdata as a read-write destination, which the emitter
// prints as a returning atomic (th:TH_ATOMIC_RETURN). The ::noret form selects the
// fire-and-forget encoding instead: vdata only supplies the operand.
bool hasNoReturnForm(const std::string& mnemonic) {
    return mnemonic == "buffer_atomic_add_f32";
}

SelectedForm selectForm(const nb::dict& record, const HwInstDesc& desc,
                        const std::string& mnemonic, size_t itemIndex) {
    const std::string form = requireString(record, "form", itemIndex);
    const std::string primary = "gfx1250::" + mnemonic;
    if (hasNoReturnForm(mnemonic)) {
        if (form == primary + "::noret") return SelectedForm::NoReturn;
        fail(itemIndex, "instruction '" + mnemonic + "' is only supported in form '" + primary +
                            "::noret'");
    }
    if (form == primary) return SelectedForm::Primary;
    // tensor_load_to_lds and tensor_store_from_lds with all four descriptor groups (a tensor of
    // more than two dimensions); the primary form takes the two-group shape.
    if (hasOptionalTensorGroups(mnemonic) && form == primary + "::four_groups")
        return SelectedForm::FourGroups;
    if (form == primary + "::vop3") {
        if (desc.promotedFormat == MicrocodeFormat::NONE || desc.promotedFields.empty())
            fail(itemIndex, "form '" + form + "' requests a promoted encoding that instruction '" +
                                mnemonic + "' does not provide");
        return SelectedForm::Promoted;
    }

    const bool selectedExpansion =
        form == primary + "::terminator" ||
        (mnemonic == "s_nop" && form == primary + "::mode_hazard") ||
        (mnemonic == "s_set_vgpr_msb" && form == primary + "::generated") ||
        (mnemonic == "v_nop" && form == primary + "::from_repeat") ||
        ((mnemonic == "s_wait_dscnt" || mnemonic == "s_wait_kmcnt" ||
          mnemonic == "s_wait_loadcnt" || mnemonic == "s_wait_storecnt") &&
         form == primary + "::from_s_waitcnt");
    if (selectedExpansion) return SelectedForm::Primary;

    fail(itemIndex, "form '" + form + "' does not select instruction '" + mnemonic + "'");
}

void validateOperandCounts(const HwInstDesc& desc, size_t destCount, size_t srcCount,
                           bool promoted, size_t itemIndex) {
    size_t expectedDest = 0;
    size_t expectedSrc = 0;
    const auto fields = promoted ? desc.promotedFields : desc.operandFields;
    for (const auto& field : fields) {
        if (field.isDest)
            ++expectedDest;
        else
            ++expectedSrc;
    }
    const bool tensorSpec =
        hasOptionalTensorGroups(desc.mnemonic) && destCount == 0 && srcCount == 2;
    if (!tensorSpec && (destCount != expectedDest || srcCount != expectedSrc)) {
        fail(itemIndex, "instruction '" + std::string(desc.mnemonic) + "' expects " +
                            std::to_string(expectedDest) + " dst and " +
                            std::to_string(expectedSrc) + " src operands, got " +
                            std::to_string(destCount) + " dst and " +
                            std::to_string(srcCount) + " src");
    }
}

// SCC is not a scalar operand here: the emitter treats every SCC source as implicit and never
// prints it, so an explicit SCC operand would be dropped from the emitted line. validateOperand
// also rejects SCC in fields that are not scalar.
bool isScalarRegister(RegType type) {
    return type == RegType::S || type == RegType::VCC ||
           type == RegType::VCC_LO || type == RegType::VCC_HI || type == RegType::EXEC ||
           type == RegType::EXEC_LO || type == RegType::EXEC_HI;
}

bool isM0(const StinkyRegister& operand) {
    return operand.dataType == StinkyRegister::Type::Register && operand.reg.type == RegType::M &&
           operand.reg.idx == 0 && operand.reg.num == 1;
}

bool fieldRequiresVgpr(FieldType type) {
    return type == FieldType::vgpr || type == FieldType::src_vgpr;
}

bool fieldRequiresScalar(FieldType type) {
    return type == FieldType::sreg || type == FieldType::sreg_m0 ||
           type == FieldType::sgpr || type == FieldType::sdst || type == FieldType::ssrc;
}

bool fieldRequiresPhysicalScalar(FieldType type) {
    return type == FieldType::sreg || type == FieldType::sreg_m0 ||
           type == FieldType::sgpr || type == FieldType::sdst;
}

bool fieldRequiresInteger(FieldType type) {
    return type == FieldType::simm16 || type == FieldType::simm32 ||
           type == FieldType::simm24 || type == FieldType::simm5 ||
           type == FieldType::set_vgpr_msb || type == FieldType::sleep ||
           type == FieldType::ssrc_barrier_id || type == FieldType::delay ||
           type == FieldType::smem_offset_nok ||
           type == FieldType::wait_alu || type == FieldType::wait_mem_ds;
}

bool isNamedScalarSpecial(const std::string& value) {
    constexpr std::string_view prefix = "ttmp";
    if (!value.starts_with(prefix) || value.size() == prefix.size()) return false;
    if (!std::all_of(value.begin() + static_cast<std::ptrdiff_t>(prefix.size()), value.end(),
                     [](char c) { return std::isdigit(static_cast<unsigned char>(c)); }))
        return false;
    unsigned index = 0;
    for (auto it = value.begin() + static_cast<std::ptrdiff_t>(prefix.size()); it != value.end(); ++it)
        index = index * 10 + static_cast<unsigned>(*it - '0');
    return index < 16;
}

bool allowsTtmp(const HwInstDesc& desc, bool isDest, size_t operandIndex,
                FieldType fieldType) {
    if (isDest || operandIndex != 0 || fieldType != FieldType::ssrc) return false;
    const std::string_view mnemonic(desc.mnemonic);
    return mnemonic == "s_and_b32" || mnemonic == "s_bfe_u32" || mnemonic == "s_cselect_b32" ||
           mnemonic == "s_lshr_b32" || mnemonic == "s_mov_b32" || mnemonic == "s_mul_i32";
}

// A source field that encodes any scalar source code: the SALU ssrc and the VALU src. M0 and null
// are source codes there (CDNA5 ISA tables 27 and 33).
bool isScalarSourceField(const HwInstDesc& desc, const HwInstDesc::OperandFieldDesc& field,
                         bool isDest, size_t operandIndex) {
    if (isDest || (field.fieldType != FieldType::ssrc && field.fieldType != FieldType::src))
        return false;
    // The first source of these forms is a VGPR although the field is typed src (llvm-mc rejects
    // m0 and null there).
    const std::string_view mnemonic(desc.mnemonic);
    return operandIndex != 0 ||
           (mnemonic != "v_permlanex16_b32" && mnemonic != "v_permlane16_swap_b32");
}

bool allowsM0(const HwInstDesc& desc, bool isDest, size_t operandIndex,
              const HwInstDesc::OperandFieldDesc& field) {
    const FieldType fieldType = field.fieldType;
    // llvm-mc rejects m0 in every 64-bit source of the allowlisted instructions.
    if (isScalarSourceField(desc, field, isDest, operandIndex) && field.fieldSizeBits != 64)
        return true;
    // M0 is also a scalar destination code, except for a 64-bit destination.
    if (isDest && fieldType == FieldType::sdst && field.fieldSizeBits != 64) return true;
    const std::string_view mnemonic(desc.mnemonic);
    if (mnemonic == "s_prefetch_inst")
        return !isDest && operandIndex == 2 && fieldType == FieldType::smem_offset_nok;
    return fieldType == FieldType::sreg_m0;
}

// v_mad_co_u64_u32 and v_subrev_co_ci_u32 write their carry, and v_div_scale_f32 its
// VCC flag, to an SGPR/VCC, or discard it with null. The VOP2 v_subrev_co_ci_u32 carries out
// to VCC only (its field is typed vcc), so only its VOP3 form takes null.
bool isNullCarryDestination(const StinkyRegister& operand, const HwInstDesc& desc,
                            const HwInstDesc::OperandFieldDesc& field, size_t operandIndex) {
    const std::string_view mnemonic(desc.mnemonic);
    return operand.dataType == StinkyRegister::Type::LiteralString &&
           operand.literalValue == "null" && operandIndex == 1 &&
           (mnemonic == "v_mad_co_u64_u32" || mnemonic == "v_div_scale_f32" ||
            (mnemonic == "v_subrev_co_ci_u32" && field.fieldType != FieldType::vcc));
}

void validateRegisterRange(const StinkyRegister& operand, const ArchHelper::ArchInfo& archInfo,
                           const std::string& location, size_t itemIndex,
                           bool allowAuditedVgprBoundaryCrossing = false) {
    if (operand.reg.num == 0) fail(itemIndex, location + " register count must be positive");
    if (operand.reg.offset != 0)
        fail(itemIndex, location +
                            " must already be low-bit materialized; Register.offset must be zero");

    const uint64_t end = static_cast<uint64_t>(operand.reg.idx) + operand.reg.num;
    if (operand.reg.type == RegType::V && end > archInfo.maxVGPR &&
        !allowAuditedVgprBoundaryCrossing)
        fail(itemIndex, location + " VGPR range exceeds the directly encoded target range");
    if (operand.reg.type == RegType::S && end > archInfo.maxSGPR)
        fail(itemIndex, location + " SGPR range exceeds the target range");
    if ((operand.reg.type == RegType::A || operand.reg.type == RegType::ACC ||
         operand.reg.type == RegType::AGPR) &&
        (archInfo.maxAGPR == 0 || end > archInfo.maxAGPR))
        fail(itemIndex, location + " AGPR range is unsupported on this target");
}

void validateOperand(const StinkyRegister& operand, const HwInstDesc& desc,
                     const HwInstDesc::OperandFieldDesc& field,
                     const ArchHelper::ArchInfo& archInfo, GfxArchID arch, bool isDest,
                     size_t operandIndex, const std::string& location, size_t itemIndex) {
    if (operand.dataType == StinkyRegister::Type::Invalid)
        fail(itemIndex, location + " cannot be an invalid/null Register");
    if (operand.dataType == StinkyRegister::Type::HwReg) {
        if (field.fieldType != FieldType::hwreg)
            fail(itemIndex, location + " hwreg operand is only valid for a hardware-register field");
        if (operand.hwreg.size == 0 || operand.hwreg.offset + operand.hwreg.size > 32)
            fail(itemIndex, location + " hwreg slice must fit in 32 bits");
        if (HwReg::idToName(arch, operand.hwreg.id).empty())
            fail(itemIndex, location + " hwreg id is not defined for the selected target");
        return;
    }
    if (field.fieldType == FieldType::hwreg)
        fail(itemIndex, location + " hardware-register field requires a structured hwreg operand");
    if (field.isDest && isNullCarryDestination(operand, desc, field, operandIndex)) return;
    if (field.isDest && operand.dataType != StinkyRegister::Type::Register)
        fail(itemIndex, location + " destination must be a physical register");

    if (operand.dataType == StinkyRegister::Type::LiteralString) {
        if (field.fieldType == FieldType::label) {
            if (!isLabelName(operand.literalValue))
                fail(itemIndex, location + " is not a valid label name");
            return;
        }
        const std::string_view mnemonic(desc.mnemonic ? desc.mnemonic : "");
        if (operand.literalValue == "off" && field.encodeField == EncodeField::saddr &&
            (mnemonic == "flat_load_b32" || mnemonic == "flat_store_b32" ||
             takesSaddrOrOff(mnemonic)))
            return;
        if (operand.literalValue == "null" &&
            isScalarSourceField(desc, field, isDest, operandIndex))
            return;
        if (!isNamedScalarSpecial(operand.literalValue) ||
            !allowsTtmp(desc, isDest, operandIndex, field.fieldType))
            fail(itemIndex, location +
                                " string literals are only allowed for an audited TTMP scalar "
                                "source field or a compatible typed label");
        return;
    }

    if (field.fieldType == FieldType::label)
        fail(itemIndex, location + " label field requires a string target");

    if (field.fieldType == FieldType::sreg_m0) {
        // Buffer soffset: one SGPR, m0, or zero, which the emitter writes as null. The
        // field only names a register, so it has no room for negate/absolute flags.
        if (operand.dataType == StinkyRegister::Type::LiteralInt) {
            if (operand.literalInt != 0)
                fail(itemIndex, location + " soffset immediate must be 0 (null)");
            return;
        }
        if (!isM0(operand)) {
            if (operand.dataType != StinkyRegister::Type::Register ||
                operand.reg.type != RegType::S || operand.reg.num != 1)
                fail(itemIndex, location + " soffset requires one SGPR, m0 or 0 (null)");
            validateRegisterRange(operand, archInfo, location, itemIndex);
        }
        if (operand.reg.isMinus || operand.reg.isAbs)
            fail(itemIndex, location + " soffset does not support negate/absolute flags");
        return;
    }

    if (isM0(operand)) {
        if (operand.reg.isMinus || operand.reg.isAbs)
            fail(itemIndex, location + " m0 does not take a negate or absolute flag");
        if (!allowsM0(desc, isDest, operandIndex, field))
            fail(itemIndex, location + " m0 is not valid for this operand field");
        return;
    }

    if (field.fieldType == FieldType::smem_offset) {
        if (operand.dataType == StinkyRegister::Type::LiteralInt) return;
        if (operand.dataType != StinkyRegister::Type::Register ||
            operand.reg.type != RegType::S)
            fail(itemIndex, location + " SMEM offset requires an integer literal or SGPR");
        validateRegisterRange(operand, archInfo, location, itemIndex);
        if (operand.reg.num != 1)
            fail(itemIndex, location + " SMEM offset SGPR must have register width 1");
        return;
    }

    if (fieldRequiresInteger(field.fieldType)) {
        if (operand.dataType != StinkyRegister::Type::LiteralInt)
            fail(itemIndex, location + " immediate field requires an integer Register literal");
        const int64_t value = operand.literalInt;
        if (field.fieldType == FieldType::set_vgpr_msb && (value < 0 || value > 0xffff))
            fail(itemIndex, location + " s_set_vgpr_msb immediate must be in [0, 65535]");
        if (field.fieldType == FieldType::simm16 && (value < -32768 || value > 65535))
            fail(itemIndex, location + " 16-bit immediate is out of range");
        if (field.fieldType == FieldType::simm24 &&
            (value < -(1 << 23) || value > (1 << 24) - 1))
            fail(itemIndex, location + " 24-bit signed/raw immediate is out of range");
        if (field.fieldType == FieldType::simm5 && (value < 0 || value > 31))
            fail(itemIndex, location + " 5-bit immediate is out of range");
        return;
    }

    if (operand.dataType != StinkyRegister::Type::Register) {
        if (fieldRequiresVgpr(field.fieldType) || fieldRequiresPhysicalScalar(field.fieldType) ||
            field.fieldType == FieldType::vcc || field.fieldType == FieldType::exec)
            fail(itemIndex, location + " field requires a physical register");
        return;
    }

    const bool auditedDsLoadB128BoundaryCrossing =
        std::string_view(desc.mnemonic) == "ds_load_b128" && isDest && operandIndex == 0 &&
        operand.reg.type == RegType::V && operand.reg.idx == 254 && operand.reg.num == 4;
    validateRegisterRange(operand, archInfo, location, itemIndex,
                          auditedDsLoadB128BoundaryCrossing);
    // The float forms whose NEG bits are audited: a negated VGPR source at
    // these positions.
    const std::string_view mnemonic(desc.mnemonic);
    const bool auditedNegatedFloatSource =
        !isDest && operand.reg.type == RegType::V && operand.reg.isMinus && !operand.reg.isAbs &&
        ((mnemonic == "v_fma_f32" && operandIndex <= 2) ||
         ((mnemonic == "v_add_f32" || mnemonic == "v_mul_f32" || mnemonic == "v_max_num_f32") &&
          operandIndex <= 1) ||
         (mnemonic == "v_exp_f32" && operandIndex == 0));
    if ((operand.reg.isMinus || operand.reg.isAbs) && !auditedNegatedFloatSource)
        fail(itemIndex, location +
                            " per-operand negate/absolute flags are "
                            "unsupported outside the audited "
                            "VGPR sources of v_add_f32, v_exp_f32, "
                            "v_fma_f32, v_max_num_f32 and "
                            "v_mul_f32");
    if (fieldRequiresVgpr(field.fieldType) && operand.reg.type != RegType::V)
        fail(itemIndex, location + " field requires a VGPR");
    if (fieldRequiresScalar(field.fieldType) && field.fieldType != FieldType::sreg_m0 &&
        !isScalarRegister(operand.reg.type))
        fail(itemIndex, location + " field requires a scalar register");
    if (operand.reg.type == RegType::SCC)
        fail(itemIndex, location + " explicit SCC operand is not supported");
    // A v_cmpx_* destination is EXEC, which its exec field checks below.
    if (desc.microcode == MicrocodeFormat::MC_VOPC && isDest && operandIndex == 0 &&
        field.fieldType != FieldType::exec && operand.reg.type != RegType::S &&
        operand.reg.type != RegType::VCC && operand.reg.type != RegType::VCC_LO &&
        operand.reg.type != RegType::VCC_HI)
        fail(itemIndex, location + " VOPC destination requires an SGPR or VCC register");
    if (field.fieldType == FieldType::vcc && operand.reg.type != RegType::VCC &&
        operand.reg.type != RegType::VCC_LO && operand.reg.type != RegType::VCC_HI)
        fail(itemIndex, location + " field requires VCC");
    if (field.fieldType == FieldType::exec && operand.reg.type != RegType::EXEC &&
        operand.reg.type != RegType::EXEC_LO && operand.reg.type != RegType::EXEC_HI)
        fail(itemIndex, location + " field requires EXEC");
    // A wave32 v_cmpx_* writes EXEC_LO.
    if (field.fieldType == FieldType::exec && archInfo.waveFrontSize == 32 &&
        operand.reg.type == RegType::EXEC_HI)
        fail(itemIndex, location + " field requires EXEC_LO in wave32");

    if (field.fieldSizeBits != 0) {
        const uint16_t expectedCount = std::max<uint16_t>(1, (field.fieldSizeBits + 31) / 32);
        const bool wave32M64 = field.isM64 && archInfo.waveFrontSize == 32 &&
                               expectedCount == 2 && operand.reg.num == 1;
        if (operand.reg.num != expectedCount && !wave32M64)
            fail(itemIndex, location + " has register width " + std::to_string(operand.reg.num) +
                                ", expected " + std::to_string(expectedCount));
        // An SGPR tuple of three or more registers starts at a multiple of four.
        if (operand.reg.type == RegType::S && field.fieldSizeBits >= 96 && operand.reg.idx % 4 != 0)
            fail(itemIndex, location + " SGPR range must start at a multiple of 4, got s" +
                                std::to_string(operand.reg.idx));
    }
}

void validateOperands(const HwInstDesc& desc, const std::vector<StinkyRegister>& dests,
                      const std::vector<StinkyRegister>& srcs,
                      const ArchHelper::ArchInfo& archInfo, GfxArchID arch,
                      bool promoted, size_t itemIndex) {
    size_t destIndex = 0;
    size_t srcIndex = 0;
    const auto fields = promoted ? desc.promotedFields : desc.operandFields;
    // With an SGPR-pair saddr, the vaddr of a two-form global store is a 32-bit offset.
    const bool saddrOffsetForm = takesSaddrOrOff(desc.mnemonic) && srcs.size() == 3 &&
                                 srcs[2].dataType == StinkyRegister::Type::Register;
    for (const auto& declaredField : fields) {
        HwInstDesc::OperandFieldDesc field = declaredField;
        if (saddrOffsetForm && field.encodeField == EncodeField::vaddr) field.fieldSizeBits = 32;
        const bool isDest = field.isDest;
        const size_t operandIndex = isDest ? destIndex++ : srcIndex++;
        const auto& operands = isDest ? dests : srcs;
        if (operandIndex >= operands.size()) {
            if (hasOptionalTensorGroups(desc.mnemonic) && !isDest && srcs.size() == 2) continue;
            fail(itemIndex, "internal operand-count validation mismatch");
        }
        validateOperand(operands.at(operandIndex), desc, field, archInfo, arch,
                        isDest, operandIndex,
                        std::string(isDest ? "dst[" : "src[") +
                            std::to_string(operandIndex) + "]",
                        itemIndex);
    }
}

std::string trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t");
    if (first == std::string::npos) return "";
    const auto last = value.find_last_not_of(" \t");
    return value.substr(first, last - first + 1);
}

bool isHexDigit(char c) {
    return std::isxdigit(static_cast<unsigned char>(c)) != 0;
}

std::string validateCustomEncoding(std::string text, size_t itemIndex) {
    if (text.empty()) fail(itemIndex, "custom encoding text must not be empty");
    if (text.find('\0') != std::string::npos)
        fail(itemIndex, "custom encoding text must not contain NUL bytes");

    std::istringstream stream(text);
    std::string line;
    size_t lineNumber = 0;
    size_t encodedWords = 0;
    while (std::getline(stream, line)) {
        ++lineNumber;
        std::string stripped = trim(line);
        if (stripped.empty()) continue;
        constexpr std::string_view prefix = ".long 0x";
        if (!stripped.starts_with(prefix) || stripped.size() != prefix.size() + 8 ||
            !std::all_of(stripped.begin() + static_cast<std::ptrdiff_t>(prefix.size()),
                         stripped.end(), isHexDigit)) {
            fail(itemIndex, "custom line " + std::to_string(lineNumber) +
                                " must be exactly '.long 0x' followed by 8 hexadecimal digits");
        }
        ++encodedWords;
    }
    if (encodedWords == 0) fail(itemIndex, "custom encoding must contain at least one .long word");
    if (text.back() != '\n') text.push_back('\n');
    return text;
}

std::string validateStandaloneComment(const std::string& text, size_t itemIndex) {
    if (text.find_first_of("\r\n") != std::string::npos)
        fail(itemIndex, "field 'text' must be a single line");
    if (text.find('\0') != std::string::npos)
        fail(itemIndex, "field 'text' must not contain NUL bytes");
    return "// " + text + "\n";
}

// One validated half of a "dual" record. parseDualComponent checks it with validateOperands only:
// the pair is emitted as a TEXTBLOCK, so the IR verifier that checks typed instructions never
// sees it.
struct DualComponent {
    std::string mnemonic;
    const HwInstDesc* desc = nullptr;
    std::vector<StinkyRegister> dests;
    std::vector<StinkyRegister> srcs;
    int64_t bitop3 = -1;  // the truth table of v_dual_bitop2_b32
};

DualComponent parseDualComponent(const nb::dict& record, const char* key,
                                 const ArchHelper::ArchInfo& archInfo, GfxArchID arch,
                                 size_t itemIndex) {
    nb::handle value = require(record, key, itemIndex);
    if (!PyDict_Check(value.ptr()))
        fail(itemIndex, std::string("field '") + key + "' must be a dict");
    nb::dict component = nb::borrow<nb::dict>(value);
    rejectUnknownKeys(component, {"mnemonic", "dst", "src", "modifiers"}, itemIndex);
    DualComponent result;
    result.mnemonic = requireString(component, "mnemonic", itemIndex);
    if (!isVopdComponent(result.mnemonic))
        fail(itemIndex, std::string("dual ") + key + " '" + result.mnemonic +
                            "' is not a VOPD component the bridge supports");
    const auto& mnemonicMap = archInfo.getMnemonicToIsaOpcodeMap();
    auto opcodeIt = mnemonicMap.find(result.mnemonic);
    if (opcodeIt == mnemonicMap.end())
        fail(itemIndex, "unknown VOPD component '" + result.mnemonic + "'");
    result.desc = getMCIDByIsaOp(opcodeIt->second, arch);
    if (!result.desc || !result.desc->mnemonic)
        fail(itemIndex, "VOPD component '" + result.mnemonic + "' has no hardware descriptor");
    result.dests = parseOperands(component, "dst", itemIndex);
    result.srcs = parseOperands(component, "src", itemIndex);
    validateOperandCounts(*result.desc, result.dests.size(), result.srcs.size(), false, itemIndex);
    validateOperands(*result.desc, result.dests, result.srcs, archInfo, arch, false, itemIndex);
    const bool bitop2 = result.mnemonic == "v_dual_bitop2_b32";
    if (nb::handle modifiers = find(component, "modifiers"); modifiers.is_valid()) {
        if (!PyDict_Check(modifiers.ptr())) fail(itemIndex, "dual modifiers must be a dict");
        nb::dict data = nb::borrow<nb::dict>(modifiers);
        rejectUnknownKeys(data, {"bitop3"}, itemIndex);
        if (!bitop2) fail(itemIndex, "modifier 'bitop3' is only valid on v_dual_bitop2_b32");
        result.bitop3 = optionalInteger(data, "bitop3", -1, itemIndex);
    }
    if (bitop2 && !(0 <= result.bitop3 && result.bitop3 <= 0xff))
        fail(itemIndex, "v_dual_bitop2_b32 requires a bitop3 truth table in [0, 255]");
    return result;
}

// True if the 64-bit VOPD encoding has no opcode for \p mnemonic as the X (\p isX) or Y half,
// so a pair with it is VOPD3 (CDNA5 ISA, VOPD X/Y opcode tables).
bool isVopd3OnlyComponent(std::string_view mnemonic, bool isX) {
    if (mnemonic == "v_dual_fma_f32" || mnemonic == "v_dual_bitop2_b32") return true;
    return isX && (mnemonic == "v_dual_add_nc_u32" || mnemonic == "v_dual_sub_nc_u32" ||
                   mnemonic == "v_dual_lshlrev_b32" || mnemonic == "v_dual_lshrrev_b32" ||
                   mnemonic == "v_dual_ashrrev_i32");
}

// The line of a VOPD/VOPD3 pair: each half as the emitter prints it, joined by " :: ".
// The assembler takes a v_dual_cndmask_b32 without its select only in VOPD, where it reads
// VCC implicitly; VOPD3 needs the select written out. So the select is written when the pair
// is VOPD3 whatever the registers: a half selects with an SGPR, a half has no VOPD opcode, or
// the destinations have the same parity (VOPD needs one even and one odd).
std::string formatDual(DualComponent& x, DualComponent& y, GfxArchID arch,
                       const StinkyAsmEmitter& emitter) {
    auto isCndmask = [](const DualComponent& c) { return c.mnemonic == "v_dual_cndmask_b32"; };
    const bool sameParity = x.dests[0].reg.idx % 2 == y.dests[0].reg.idx % 2;
    const bool explicitSelect =
        (isCndmask(x) || isCndmask(y)) &&
        ((isCndmask(x) && !isVccLo(x.srcs.back())) || (isCndmask(y) && !isVccLo(y.srcs.back())) ||
         isVopd3OnlyComponent(x.mnemonic, true) || isVopd3OnlyComponent(y.mnemonic, false) ||
         sameParity);
    Function scratch("dual");
    BasicBlock* block = scratch.createBasicBlock("dual");
    AsmIRBuilder builder(*block, arch);
    std::string line;
    for (DualComponent* component : {&x, &y}) {
        StinkyInstruction* inst = builder.create(component->desc);
        auto srcs = component->srcs;
        if (isCndmask(*component) && !explicitSelect) srcs.pop_back();
        inst->setDestRegs(component->dests);
        inst->setSrcRegs(srcs);
        std::string text = StinkyAsmEmitter(emitter).emit(*inst);
        const auto first = text.find_first_not_of(" \t");
        const auto last = text.find_last_not_of(" \t\r\n");
        text = first == std::string::npos ? std::string() : text.substr(first, last - first + 1);
        if (component->bitop3 >= 0) {
            std::ostringstream table;
            table << " bitop3:0x" << std::hex << component->bitop3;
            text += table.str();
        }
        if (!line.empty()) line += " :: ";
        line += text;
    }
    return line;
}

std::string emitAsm(const std::string& archName, uint32_t waveSize, const nb::list& items) {
    const auto& archHelper = ArchHelper::getInstance();
    const auto* archInfo = archHelper.getArchInfo(archName);
    if (!archInfo)
        throw nb::value_error(("emit_asm: unsupported architecture '" + archName + "'").c_str());
    if (waveSize != archInfo->waveFrontSize) {
        throw nb::value_error(("emit_asm: wave_size " + std::to_string(waveSize) +
                               " does not match " + archName + " wave size " +
                               std::to_string(archInfo->waveFrontSize))
                                  .c_str());
    }
    const GfxArchID arch = archHelper.getGfxArchID(archName);

    // Promoted descriptors and their mnemonic storage must outlive every IR
    // object that refers to them, including Function destruction.
    std::vector<std::unique_ptr<std::string>> selectedMnemonicStorage;
    std::vector<std::unique_ptr<HwInstDesc>> selectedDescriptorStorage;
    std::deque<std::vector<HwInstDesc::OperandFieldDesc>> selectedFieldStorage;
    Function function("emit_asm");
    BasicBlock* block = function.createBasicBlock("entry");
    AsmIRBuilder builder(*block, arch);
    size_t typedInstructionCount = 0;
    bool requiresM0WidthBypass = false;
    std::unordered_set<std::string> labels;
    std::vector<std::pair<std::string, size_t>> branchTargets;

    AsmEmitterOptions dualOptions;
    dualOptions.emitCycleInfo = false;
    dualOptions.emitBlankLines = false;
    dualOptions.useSymbolicNames = false;
    const StinkyAsmEmitter dualEmitter(dualOptions);

    size_t itemIndex = 0;
    for (nb::handle item : items) {
        if (!PyDict_Check(item.ptr())) fail(itemIndex, "record must be a dict");
        nb::dict record = nb::borrow<nb::dict>(item);
        const std::string kind = requireString(record, "kind", itemIndex);

        if (kind == "instruction") {
            rejectUnknownKeys(record, {"kind", "form", "mnemonic", "dst", "src", "target",
                                       "modifiers", "comment"}, itemIndex);
            const std::string mnemonic = requireString(record, "mnemonic", itemIndex);
            const auto& mnemonicMap = archInfo->getMnemonicToIsaOpcodeMap();
            auto opcodeIt = mnemonicMap.find(mnemonic);
            if (opcodeIt == mnemonicMap.end()) {
                std::string message = "unknown instruction '" + mnemonic;
                message += "' for ";
                message += archName;
                fail(itemIndex, message);
            }
            if (!isSupportedTypedInstruction(mnemonic))
                fail(itemIndex, "instruction '" + mnemonic +
                                    "' is unsupported by the T01 typed bridge allowlist");
            const HwInstDesc* desc = getMCIDByIsaOp(opcodeIt->second, arch);
            if (!desc || !desc->mnemonic)
                fail(itemIndex, "instruction '" + mnemonic + "' has no hardware descriptor");
            const SelectedForm selectedForm = selectForm(record, *desc, mnemonic, itemIndex);
            const bool promoted = selectedForm == SelectedForm::Promoted;
            if (selectedForm == SelectedForm::NoReturn) {
                // Same descriptor, with the read-write vdata destination demoted to a plain
                // source, so the instruction has no destination and prints no
                // th:TH_ATOMIC_RETURN.
                auto& fields = selectedFieldStorage.emplace_back(desc->operandFields.begin(),
                                                                 desc->operandFields.end());
                for (auto& field : fields) {
                    if (!field.isDest) continue;
                    field.isDest = 0;
                    field.isReadWrite = 0;
                }
                auto selected = std::make_unique<HwInstDesc>(*desc);
                selected->operandFields = {fields.data(), fields.size()};
                selectedDescriptorStorage.push_back(std::move(selected));
                desc = selectedDescriptorStorage.back().get();
            }

            auto dests = parseOperands(record, "dst", itemIndex);
            auto srcs = parseOperands(record, "src", itemIndex);
            nb::handle targetValue = find(record, "target");
            if (hasLabelField(*desc)) {
                if (!targetValue.is_valid())
                    fail(itemIndex, "branch instruction '" + mnemonic + "' requires 'target'");
                if (!srcs.empty())
                    fail(itemIndex, "branch instruction '" + mnemonic +
                                        " uses 'target'; explicit src operands are not allowed");
                if (!PyUnicode_Check(targetValue.ptr()))
                    fail(itemIndex, "field 'target' must be a string");
                std::string target = nb::cast<std::string>(targetValue);
                if (!isLabelName(target)) fail(itemIndex, "field 'target' is not a valid label name");
                srcs.emplace_back(target);
                branchTargets.emplace_back(target, itemIndex);
            } else if (targetValue.is_valid()) {
                fail(itemIndex,
                     "field 'target' is only valid for an instruction with a label operand");
            }
            if (hasOptionalTensorGroups(mnemonic)) {
                const size_t groups = selectedForm == SelectedForm::FourGroups ? 4 : 2;
                if (srcs.size() != groups)
                    fail(itemIndex, "form '" + requireString(record, "form", itemIndex) +
                                        "' takes " + std::to_string(groups) +
                                        " descriptor groups, got " + std::to_string(srcs.size()));
            }
            validateOperandCounts(*desc, dests.size(), srcs.size(), promoted, itemIndex);
            validateOperands(*desc, dests, srcs, *archInfo, arch, promoted, itemIndex);
            // The hardware supports v_lshl_add_u64 shift counts 0-4 only and treats others as 0.
            if (mnemonic == "v_lshl_add_u64" &&
                srcs[1].dataType == StinkyRegister::Type::LiteralInt &&
                (srcs[1].literalInt < 0 || srcs[1].literalInt > 4))
                fail(itemIndex, "v_lshl_add_u64 shift count must be in [0, 4]");
            requiresM0WidthBypass = requiresM0WidthBypass ||
                                    std::any_of(dests.begin(), dests.end(), isM0) ||
                                    std::any_of(srcs.begin(), srcs.end(), isM0);

            const HwInstDesc* selectedDesc = desc;
            if (promoted) {
                selectedMnemonicStorage.push_back(
                    std::make_unique<std::string>(mnemonic + "_e64"));
                auto selected = std::make_unique<HwInstDesc>(*desc);
                selected->mnemonic = selectedMnemonicStorage.back()->c_str();
                selected->microcode = desc->promotedFormat;
                selected->operandFields = desc->promotedFields;
                selected->promotedFormat = MicrocodeFormat::NONE;
                selected->promotedFields = {};
                selectedDescriptorStorage.push_back(std::move(selected));
                selectedDesc = selectedDescriptorStorage.back().get();
            }

            StinkyInstruction* inst = builder.create(selectedDesc);
            inst->setDestRegs(dests);
            inst->setSrcRegs(srcs);
            addModifiers(*inst, record, itemIndex);
            if (nb::handle comment = find(record, "comment"); comment.is_valid()) {
                if (!PyUnicode_Check(comment.ptr()))
                    fail(itemIndex, "field 'comment' must be a string");
                std::string text = nb::cast<std::string>(comment);
                if (text.find_first_of("\r\n") != std::string::npos)
                    fail(itemIndex, "field 'comment' must be a single line");
                inst->addModifier(CommentData{text});
            }
            ++typedInstructionCount;
        } else if (kind == "label") {
            rejectUnknownKeys(record, {"kind", "name", "alignment"}, itemIndex);
            std::string name = requireString(record, "name", itemIndex);
            if (!isLabelName(name)) fail(itemIndex, "field 'name' is not a valid label name");
            if (!labels.insert(name).second) fail(itemIndex, "duplicate label '" + name + "'");
            int64_t alignment = 1;
            if (nb::handle value = find(record, "alignment"); value.is_valid())
                alignment = requireInteger(value, "alignment", itemIndex);
            if (alignment < 1 || alignment > std::numeric_limits<uint16_t>::max())
                fail(itemIndex, "field 'alignment' must be in [1, 65535]");
            if ((alignment & (alignment - 1)) != 0)
                fail(itemIndex, "field 'alignment' must be a power of two");
            builder.createLabel(name, static_cast<uint16_t>(alignment));
        } else if (kind == "alignment") {
            rejectUnknownKeys(record, {"kind", "bytes"}, itemIndex);
            int64_t alignment =
                requireInteger(require(record, "bytes", itemIndex), "bytes", itemIndex);
            if (alignment < 1 || alignment > std::numeric_limits<int32_t>::max())
                fail(itemIndex, "field 'bytes' must be in [1, 2147483647]");
            if ((alignment & (alignment - 1)) != 0)
                fail(itemIndex, "field 'bytes' must be a power of two");
            AsmDirective* directive = builder.createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::ALIGN;
            directive->name = ".align";
            directive->intValue = alignment;
        } else if (kind == "comment") {
            rejectUnknownKeys(record, {"kind", "text"}, itemIndex);
            std::string text = validateStandaloneComment(
                requireString(record, "text", itemIndex), itemIndex);
            AsmDirective* directive = builder.createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::TEXTBLOCK;
            directive->value = std::move(text);
        } else if (kind == "blank") {
            rejectUnknownKeys(record, {"kind"}, itemIndex);
            AsmDirective* directive = builder.createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::TEXTBLOCK;
            directive->value = "\n";
        } else if (kind == "dual") {
            // One VOPD/VOPD3 dual-issue instruction: two VOPD components, X then Y. The
            // assembler picks the encoding and checks the pairing rules (VGPR banks,
            // destination parity, literals).
            rejectUnknownKeys(record, {"kind", "x", "y", "comment"}, itemIndex);
            DualComponent x = parseDualComponent(record, "x", *archInfo, arch, itemIndex);
            DualComponent y = parseDualComponent(record, "y", *archInfo, arch, itemIndex);
            std::string line = "    " + formatDual(x, y, arch, dualEmitter);
            if (nb::handle comment = find(record, "comment"); comment.is_valid()) {
                if (!PyUnicode_Check(comment.ptr()))
                    fail(itemIndex, "field 'comment' must be a string");
                std::string text = nb::cast<std::string>(comment);
                if (text.find_first_of("\r\n") != std::string::npos)
                    fail(itemIndex, "field 'comment' must be a single line");
                line += "  // " + text;
            }
            AsmDirective* directive = builder.createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::TEXTBLOCK;
            directive->value = line + "\n";
        } else if (kind == "custom") {
            rejectUnknownKeys(record, {"kind", "text"}, itemIndex);
            std::string text =
                validateCustomEncoding(requireString(record, "text", itemIndex), itemIndex);
            AsmDirective* directive = builder.createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::TEXTBLOCK;
            directive->value = std::move(text);
        } else {
            fail(itemIndex, "unknown kind '" + kind + "'");
        }
        ++itemIndex;
    }

    for (const auto& [target, sourceItem] : branchTargets) {
        if (!labels.contains(target)) fail(sourceItem, "undefined branch target '" + target + "'");
    }

    if (typedInstructionCount > 0) {
        AsmVerifierConfig config;
        config.abortOnError = false;
        // The upstream verifier models scalar fields as SGPR-like and does not
        // include RegType::M.  validateOperands above has already checked every
        // descriptor field's bank, range, and width; isM0 additionally requires
        // the exact one-register m0 spelling before this narrow verifier bypass.
        config.checkRegisterWidths = !requiresM0WidthBypass;
        config.checkRegisterRanges = false;
        config.checkReadWriteOperands = false;
        std::string error = validateStinkyIR(function, config);
        if (!error.empty())
            throw nb::value_error(("emit_asm: assembly IR validation failed: " + error).c_str());
    }

    AsmEmitterOptions options;
    options.emitCycleInfo = false;
    options.emitBlankLines = false;
    options.useSymbolicNames = false;
    StinkyAsmEmitter emitter(options);
    return emitter.emit(function);
}

}  // namespace

// Called from python_bindings.cpp, which declares it, so it cannot have internal linkage.
// NOLINTNEXTLINE(misc-use-internal-linkage)
void init_asm_bridge(nb::module_& m) {
    m.def("emit_asm", &emitAsm, nb::arg("arch"), nb::arg("wave_size"), nb::arg("items"),
          R"doc(Emit ordered, already-selected assembly records through temporary Asm IR.

Instruction records use existing Register values and exact descriptor mnemonics. The bridge
does not select forms, allocate registers, insert VGPR-MSB state, or run optimization passes.
Dual records carry the X and Y operations of a VOPD/VOPD3 instruction as VOPD component
descriptors; each half is validated like an instruction and the pair is printed as `X :: Y`, so
the assembler picks the encoding.
Standalone comment and blank records become safe TEXTBLOCK directives; comments are always prefixed
with `// ` after rejecting multiline/NUL payloads, while blanks accept no payload. Custom records are
restricted to one or more 32-bit `.long 0xXXXXXXXX` encoding directives. Their bits are trusted output
from an upstream audited typed encoder; this bridge validates spelling and ordering, not the encoded
instruction semantics or control flow.
)doc");
}
