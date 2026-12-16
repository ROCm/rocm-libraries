/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"

#include <cstddef>
#include <unordered_map>

#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

namespace stinkytofu {

std::optional<std::string> buildVRegControlFlow(const VRegTable& table, VRegControlFlow& out) {
    out = VRegControlFlow{};
    if (table.blocks.empty()) return "the VRegTable lists no blocks";
    const size_t blockCount = table.blocks.size();
    out.blocks.resize(blockCount);
    for (size_t b = 0; b < blockCount; ++b) {
        for (uint32_t successor : table.blocks[b].successors)
            if (successor >= blockCount)
                return "block " + std::to_string(b) + " has the successor " +
                       std::to_string(successor) + ", which is not a block";
        out.blocks[b].successors = table.blocks[b].successors;
    }
    uint32_t current = 0;
    for (size_t p = 0; p < table.points.size(); ++p) {
        const VRegPoint& point = table.points[p];
        if (point.block >= blockCount)
            return "point " + std::to_string(p) + " is in block " + std::to_string(point.block) +
                   ", which is not a block";
        if (point.block < current)
            return "point " + std::to_string(p) + " of block " + std::to_string(point.block) +
                   " follows a point of block " + std::to_string(current);
        current = point.block;
        if (!point.analyzed) continue;
        VRegBlockFlow& block = out.blocks[point.block];
        if (block.count == 0) block.first = static_cast<uint32_t>(out.instructions.size());
        out.instructions.push_back(
            VRegInstruction{point.block, block.count, static_cast<uint32_t>(p)});
        ++block.count;
    }
    // Blocks without an analyzed instruction start where the next block with one starts.
    uint32_t next = static_cast<uint32_t>(out.instructions.size());
    for (size_t b = blockCount; b-- > 0;) {
        if (out.blocks[b].count == 0) out.blocks[b].first = next;
        next = out.blocks[b].first;
    }
    std::vector<uint32_t> work{0};
    out.blocks[0].reachable = true;
    while (!work.empty()) {
        const uint32_t b = work.back();
        work.pop_back();
        for (uint32_t successor : out.blocks[b].successors) {
            if (out.blocks[successor].reachable) continue;
            out.blocks[successor].reachable = true;
            work.push_back(successor);
        }
    }
    return std::nullopt;
}

std::optional<std::string> firstVRegControlFlowMismatch(const Function& function,
                                                       const VRegTable& table) {
    std::unordered_map<std::string, uint32_t> blockOfLabel;
    for (size_t b = 0; b < table.blocks.size(); ++b)
        if (!blockOfLabel.emplace(table.blocks[b].label, static_cast<uint32_t>(b)).second)
            return "two blocks have the label '" + table.blocks[b].label + "'";
    size_t point = 0;
    uint32_t left = table.points.empty() ? 0 : table.points[0].instructions;
    for (const BasicBlock& bb : function) {
        for (const IRBase& node : bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isLabel(*inst)) continue;
            while (point < table.points.size() && left == 0) {
                ++point;
                if (point < table.points.size()) left = table.points[point].instructions;
            }
            if (point >= table.points.size())
                return "the function has more instructions than the VRegTable's points cover";
            --left;
            const uint32_t block = table.points[point].block;
            if (block >= table.blocks.size())
                return "an instruction is in block " + std::to_string(block) +
                       ", which is not a block";
            for (const std::string& target : getBranchTargets(*inst)) {
                const auto found = blockOfLabel.find(target);
                if (found == blockOfLabel.end())
                    return "a branch of block " + std::to_string(block) + " goes to '" + target +
                           "', which is not the label of a block";
                bool listed = false;
                for (uint32_t successor : table.blocks[block].successors)
                    listed |= successor == found->second;
                if (!listed)
                    return "a branch of block " + std::to_string(block) + " goes to '" + target +
                           "' (block " + std::to_string(found->second) +
                           "), which the VRegTable does not list as a successor";
            }
        }
    }
    while (point < table.points.size() && left == 0) {
        ++point;
        if (point < table.points.size()) left = table.points[point].instructions;
    }
    if (point < table.points.size())
        return "the VRegTable's points cover more instructions than the function has";
    return std::nullopt;
}

}  // namespace stinkytofu
