// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <charconv>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>

#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

namespace stinkytofu {

// Conservative facts from scalar eq/ne-u32 branches. Retain both equality and
// inequality so a nonzero entry guard rules out a later zero-trip exit. This is
// not value propagation: writes invalidate facts, and joins intersect them.
// Callers must resolve physical register indices before using this analysis.
struct ScalarBranchFacts {
    struct Predicate {
        uint32_t reg;
        uint32_t value;
        bool equal;
        bool operator==(const Predicate&) const = default;
    };
    std::map<std::pair<uint32_t, uint32_t>, bool> comparisons;
    std::optional<Predicate> predicate;
    std::optional<bool> scc;

    bool operator==(const ScalarBranchFacts&) const = default;

    bool merge(const ScalarBranchFacts& other) {
        bool changed = false;
        for (auto it = comparisons.begin(); it != comparisons.end();) {
            auto found = other.comparisons.find(it->first);
            if (found == other.comparisons.end() || found->second != it->second) {
                it = comparisons.erase(it);
                changed = true;
            } else {
                ++it;
            }
        }
        if (predicate && predicate != other.predicate) {
            predicate.reset();
            changed = true;
        }
        if (scc && scc != other.scc) {
            scc.reset();
            changed = true;
        }
        return changed;
    }

    /// Whether `transfer` can do anything at `inst`, whatever the facts are. A caller that carries
    /// facts over the same instructions many times need only visit these.
    static bool canTransfer(const StinkyInstruction& inst) {
        const auto opcode = inst.getUnifiedOpcode();
        if (isCall(inst) || inst.is(InstFlag::IF_ImplicitWriteSCC) || opcode == GFX::s_cmp_eq_u32 ||
            opcode == GFX::s_cmp_lg_u32)
            return true;
        for (const auto& dst : inst.getDestRegs())
            if (dst.isRegister() && (dst.reg.type == RegType::SCC || dst.reg.type == RegType::S))
                return true;
        return false;
    }

    void transfer(const StinkyInstruction& inst) {
        if (isCall(inst)) {
            *this = {};
            return;
        }
        bool writesScc = inst.is(InstFlag::IF_ImplicitWriteSCC);
        for (const auto& dst : inst.getDestRegs()) {
            if (!dst.isRegister()) continue;
            writesScc |= dst.reg.type == RegType::SCC;
            if (dst.reg.type != RegType::S) continue;
            if (dst.reg.offset != 0 || dst.isVirtualReg()) {
                comparisons.clear();
                predicate.reset();
                continue;
            }
            auto overlaps = [&](uint32_t reg) {
                return reg >= dst.reg.idx && reg - dst.reg.idx < dst.reg.num;
            };
            for (auto it = comparisons.begin(); it != comparisons.end();) {
                if (overlaps(it->first.first))
                    it = comparisons.erase(it);
                else
                    ++it;
            }
            if (predicate && overlaps(predicate->reg)) predicate.reset();
        }
        if (writesScc) {
            predicate.reset();
            scc.reset();
        }
        const auto opcode = inst.getUnifiedOpcode();
        if (opcode != GFX::s_cmp_eq_u32 && opcode != GFX::s_cmp_lg_u32) return;
        predicate.reset();
        scc.reset();
        const auto& srcs = inst.getSrcRegs();
        if (srcs.size() < 2) return;
        const StinkyRegister* reg = &srcs[0];
        const StinkyRegister* value = &srcs[1];
        if (!reg->isRegister()) std::swap(reg, value);
        const std::optional<uint32_t> literal = literalU32(*value);
        if (!reg->isRegister() || reg->isVirtualReg() || reg->reg.type != RegType::S ||
            reg->reg.num != 1 || reg->reg.offset != 0 || reg->reg.isMinus || reg->reg.isAbs ||
            !literal)
            return;
        predicate = Predicate{reg->reg.idx, *literal, opcode == GFX::s_cmp_eq_u32};
        for (const auto& [key, equal] : comparisons) {
            if (key.first != predicate->reg) continue;
            if (key.second == predicate->value) {
                scc = equal == predicate->equal;
                break;
            }
            if (equal) {
                scc = !predicate->equal;
                break;
            }
        }
    }

    /// A literal operand's value. The rocisa conversion keeps a hex immediate
    /// (`0x1`) as its spelling.
    static std::optional<uint32_t> literalU32(const StinkyRegister& operand) {
        if (operand.dataType == StinkyRegister::Type::LiteralInt)
            return static_cast<uint32_t>(operand.getLiteralInt());
        if (operand.dataType != StinkyRegister::Type::LiteralString) return std::nullopt;
        const std::string& text = operand.getLiteralString();
        if (text.size() < 3 || text[0] != '0' || (text[1] != 'x' && text[1] != 'X'))
            return std::nullopt;
        uint32_t value = 0;
        const char* end = text.data() + text.size();
        const auto [last, error] = std::from_chars(text.data() + 2, end, value, 16);
        if (error != std::errc() || last != end) return std::nullopt;
        return value;
    }

    bool assumeScc(bool value) {
        if (scc && *scc != value) return false;
        if (predicate) comparisons[{predicate->reg, predicate->value}] = value == predicate->equal;
        scc = value;
        return true;
    }
};

/// SCC value that taking the edge `pred -> succ` implies, when `pred` ends in an
/// `s_cbranch_scc0/1` and exactly one of its two successors is the branch target.
inline std::optional<bool> edgeScc(const BasicBlock& pred, const BasicBlock& succ) {
    const IRBase* terminator = pred.getTerminator();
    const auto* branch = terminator ? dyn_cast<const StinkyInstruction>(terminator) : nullptr;
    if (branch == nullptr) return std::nullopt;
    const auto opcode = branch->getUnifiedOpcode();
    if (opcode != GFX::s_cbranch_scc0 && opcode != GFX::s_cbranch_scc1) return std::nullopt;
    const auto& succs = pred.getSuccessors();
    const std::string target = getBranchTarget(*branch);
    if (succs.size() != 2 || (succs[0]->getLabel() == target) == (succs[1]->getLabel() == target))
        return std::nullopt;
    const bool taken = succ.getLabel() == target;
    return taken == (opcode == GFX::s_cbranch_scc1);
}

}  // namespace stinkytofu
