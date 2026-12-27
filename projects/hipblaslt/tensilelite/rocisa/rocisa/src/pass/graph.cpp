/* ************************************************************************
 * Copyright (C) 2025 Advanced Micro Devices, Inc.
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

#include "instruction/branch.hpp"
#include "instruction/common.hpp"
#include "instruction/mem.hpp"
#include "pass.hpp"

#include <cstdint>
#include <optional>
#include <typeinfo>
#include <unordered_map>
#include <vector>

namespace rocisa
{
    struct RegBinding
    {
        int             nativeIdx = 0;
        const ValueSet* directive = nullptr;
    };

    using RegBindings = std::unordered_map<std::string, RegBinding>;

    struct LeafSgprWrite
    {
        std::optional<int64_t> start;
        int                    count = 0;
    };

    // Both walks visit leaves in the same order. Store a write per occurrence,
    // since the same leaf can see different .set bindings at different positions.
    using LeafSgprWrites = std::vector<LeafSgprWrite>;
    std::shared_ptr<RegisterContainer> _dstSgpr(const std::vector<InstructionInput>& params);

    LeafSgprWrite _getLeafSgprWrite(const LogicalLeaf& leaf, const RegBindings& bindings)
    {
        if(!leaf.rocisaInst)
            return {};
        auto dst = _dstSgpr(leaf.rocisaInst->getParams());
        if(!dst || dst->regNum <= 0)
            return {};
        // Activation holders keep their relative index in rocisaInst even
        // after makeLogicalLeaf converts the operand to a physical register.
        if(const auto* holder = dynamic_cast<const HolderContainer*>(dst.get()))
        {
            if(const auto physicalIdx = holder->getDeferredPhysicalIdx())
                return {*physicalIdx, dst->regNum};
        }
        if(dst->isOff)
            return {};
        if(!dst->regName)
            return {dst->regIdx, dst->regNum};

        // Follow structured .set references at the use, like logical lowering.
        // A base can be rebound after an alias was defined. Missing, cyclic, or
        // unrecognised references are not evidence of a write to nativeIdx (s0
        // by default); they become an unknown clobber instead.
        auto    binding = bindings.find(dst->getRegNameWithType());
        int64_t offset  = dst->regName->getTotalOffsets();
        for(size_t depth = 0; binding != bindings.end() && depth < bindings.size(); ++depth)
        {
            const auto* directive = binding->second.directive;
            if(!directive || directive->format < -1 || directive->format > 1)
                break;
            if(directive->format != -1)
                offset += directive->offset;
            if(!directive->ref)
            {
                if(directive->value)
                    return {*directive->value + offset, dst->regNum};
                break;
            }
            binding = bindings.find(*directive->ref);
        }
        return {std::nullopt, dst->regNum};
    }

    // Find ".set AAAAA 0" and convert "s[AAAAA]" into "s0"
    void _setName2RegNum(RegisterContainer& gpr, RegBindings& assignmentDict)
    {
        if(gpr.regIdx == -1 && gpr.regName)
            gpr.regIdx = assignmentDict[gpr.getRegNameWithType()].nativeIdx
                         + gpr.regName->getTotalOffsets();
    }

    void _convertTextVariablesToRegisters(const std::shared_ptr<Module>& module,
                                          RegBindings&                  assignmentDict,
                                          LeafSgprWrites*               leafSgprWrites)
    {
        for(const auto& item : module->items())
        {
            if(auto subModule = std::dynamic_pointer_cast<Module>(item))
            {
                _convertTextVariablesToRegisters(subModule, assignmentDict, leafSgprWrites);
            }
            else if(auto inst = std::dynamic_pointer_cast<Instruction>(item))
            {
                auto params = inst->getParams();
                for(const auto& p : params)
                {
                    if(auto pptr = std::get_if<std::shared_ptr<Container>>(&p))
                    {
                        if(auto regContainer = std::dynamic_pointer_cast<RegisterContainer>(*pptr))
                            _setName2RegNum(*regContainer, assignmentDict);
                    }
                }
            }
            else if(const auto* regSet = dynamic_cast<const RegSet*>(item.get()))
            {
                // Keep the native path's existing numeric conversion. Leaf
                // analysis needs the directive itself, not the cached number.
                const int num = regSet->ref ? assignmentDict[*regSet->ref].nativeIdx + regSet->offset
                                            : static_cast<int>(*regSet->value);
                assignmentDict[regSet->name] = {num, regSet};
            }
            else if(leafSgprWrites)
            {
                if(const auto* leaf = dynamic_cast<const LogicalLeaf*>(item.get()))
                    leafSgprWrites->push_back(_getLeafSgprWrite(*leaf, assignmentDict));
                else if(const auto* valueSet = dynamic_cast<const ValueSet*>(item.get()))
                {
                    // A non-RegSet can supersede a register binding, e.g.
                    // undefineSgpr emits ".set sgprNAME, UNDEF".
                    assignmentDict[valueSet->name].directive = valueSet;
                }
            }
        }
    }

    void convertTextVariablesToRegisters(std::shared_ptr<Module> module)
    {
        RegBindings assignmentDict;
        _convertTextVariablesToRegisters(module, assignmentDict, nullptr);
    }

    // Classification used by _removeDuplicateAssignmentGPR, in its check order.
    Graph::Kind _classifyItem(const std::shared_ptr<Item>& item)
    {
        if(std::dynamic_pointer_cast<BranchInstruction>(item)
           || std::dynamic_pointer_cast<Label>(item)
           || std::dynamic_pointer_cast<MacroInstruction>(item)
           || std::dynamic_pointer_cast<_SWaitCnt>(item)
           || std::dynamic_pointer_cast<_SWaitCntVscnt>(item))
            return Graph::Kind::Reset;
        if(std::dynamic_pointer_cast<SMovB32>(item))
            return Graph::Kind::SMov;
        if(std::dynamic_pointer_cast<Instruction>(item))
            return Graph::Kind::Instr;
        return Graph::Kind::Other;
    }

    // An Instr entry resets the tracked sgpr value when its first param is an
    // sgpr range covering the list's index (only for >1 params).
    std::shared_ptr<RegisterContainer>
        _dstSgpr(const std::vector<InstructionInput>& params)
    {
        if(params.size() > 1)
        {
            if(auto pptr = std::get_if<std::shared_ptr<Container>>(&params[0]))
            {
                auto gpr = std::dynamic_pointer_cast<RegisterContainer>(*pptr);
                if(gpr && gpr->regType == "s")
                    return gpr;
            }
        }
        return nullptr;
    }

    void _pushSgprEntry(Graph&                                    graph,
                        size_t                                    i,
                        const std::shared_ptr<Item>&              item,
                        Graph::Kind                               kind,
                        bool                                      noOpt,
                        const std::shared_ptr<RegisterContainer>& dst)
    {
        bool dstHit = kind == Graph::Kind::Instr && dst && (int)i >= dst->regIdx
                      && (int)i < dst->regIdx + dst->regNum;
        graph.sgpr[i].push_back({item, graph.barrierSeq, kind, noOpt, dstHit});
    }

    void _addRegToGraph(std::shared_ptr<Item>                item,
                        const std::vector<InstructionInput>& params,
                        Graph&                               graph,
                        bool                                 noOpt)
    {
        bool                               classified = false;
        Graph::Kind                        kind       = Graph::Kind::Other;
        std::shared_ptr<RegisterContainer> dst;
        for(const auto& p : params)
        {
            if(auto pptr = std::get_if<std::shared_ptr<Container>>(&p))
            {
                auto regContainer = dynamic_cast<RegisterContainer*>(pptr->get());
                if(!regContainer)
                    continue;
                if(regContainer->regType == "acc")
                    continue;
                if(regContainer->regIdx < 0)
                {
                    std::cerr << "ERROR: negative regIdx detected!" << std::endl;
                    std::cerr << "  regContainer: " << regContainer->toString() << std::endl;
                    std::cerr << "  instruction:  " << item->toString() << std::endl;
                    throw std::runtime_error("GPR index out of range (negative regIdx)");
                }
                int    lo = regContainer->regIdx;
                int    hi = regContainer->regIdx + regContainer->regNum;
                size_t gprSize;
                if(regContainer->regType == "s")
                    gprSize = graph.sgpr.size();
                else if(regContainer->regType == "v")
                    gprSize = graph.vgprSize;
                else if(regContainer->regType == "m")
                    gprSize = graph.mgprSize;
                else if(lo < hi)
                    throw std::runtime_error("Invalid gpr type");
                else
                    continue;
                if(lo < hi && (size_t)(hi - 1) >= gprSize)
                {
                    std::cerr << "regContainer: " << regContainer->toString() << std::endl;
                    std::cerr << "gprvec.size(): " << gprSize << std::endl;
                    throw std::runtime_error("GPR index out of range");
                }
                if(regContainer->regType == "s")
                {
                    if(!classified)
                    {
                        kind       = noOpt ? Graph::Kind::Reset : _classifyItem(item);
                        dst        = _dstSgpr(params);
                        classified = true;
                    }
                    for(int i = lo; i < hi; ++i)
                    {
                        auto& list = graph.sgpr[i];
                        // Keep NoOpt entries separate so they always reset tracking.
                        if(!noOpt && !list.empty() && !list.back().noOpt
                           && list.back().item == item
                           && list.back().barrierSeq == graph.barrierSeq)
                            continue;
                        _pushSgprEntry(graph, i, item, kind, noOpt, dst);
                    }
                }
                // Track highest VGPR index seen in any instruction.  Done
                // outside the inner loop using regIdx+regNum-1 to avoid
                // repeated comparisons; acc registers are already skipped.
                else if(regContainer->regType == "v")
                {
                    int lastIdx = hi - 1;
                    if(lastIdx > graph.maxVgprSeen)
                        graph.maxVgprSeen = lastIdx;
                }
            }
        }
    }

    void _recordGraph(const std::shared_ptr<Module>& module,
                      Graph&                         graph,
                      const LeafSgprWrites&          leafSgprWrites,
                      size_t&                        nextLeaf)
    {
        for(const auto& item : module->items())
        {
            if(auto subModule = std::dynamic_pointer_cast<Module>(item))
            {
                _recordGraph(subModule, graph, leafSgprWrites, nextLeaf);
            }
            else if(std::dynamic_pointer_cast<CommonInstruction>(item)
                    || std::dynamic_pointer_cast<ReadWriteInstruction>(item)
                    || std::dynamic_pointer_cast<MacroInstruction>(item))
            {
                auto inst = std::dynamic_pointer_cast<Instruction>(item);
                _addRegToGraph(item, inst->getParams(), graph, module->isNoOpt());
            }
            else if(std::dynamic_pointer_cast<BranchInstruction>(item)
                    || std::dynamic_pointer_cast<Label>(item)
                    || std::dynamic_pointer_cast<_SWaitCnt>(item)
                    || std::dynamic_pointer_cast<_SWaitCntVscnt>(item)
                    || std::dynamic_pointer_cast<SEndpgm>(item)
                    || std::dynamic_pointer_cast<SBarrier>(item)
                    || std::dynamic_pointer_cast<SNop>(item)
                    || std::dynamic_pointer_cast<SSleep>(item))
            {
                // Barriers apply to every sgpr.  Resetting ones are recorded
                // via resetsBefore; others only matter if they write an sgpr,
                // in which case they are pushed into every list as before.
                auto kind  = _classifyItem(item);
                bool reset = kind == Graph::Kind::Reset;
                if(kind == Graph::Kind::SMov)
                {
                    for(size_t i = 0; i < graph.sgpr.size(); ++i)
                        _pushSgprEntry(graph, i, item, kind, false, nullptr);
                }
                else if(kind == Graph::Kind::Instr)
                {
                    auto dst = _dstSgpr(std::dynamic_pointer_cast<Instruction>(item)->getParams());
                    if(dst)
                        for(size_t i = 0; i < graph.sgpr.size(); ++i)
                            _pushSgprEntry(graph, i, item, kind, false, dst);
                }
                graph.barrierSeq++;
                graph.resetsBefore.push_back(graph.resetsBefore.back() + (reset ? 1 : 0));
            }
            else if(dynamic_cast<LogicalLeaf*>(item.get()))
            {
                const auto& write = leafSgprWrites.at(nextLeaf++);
                if(write.count == 0)
                    continue;
                if(!write.start || *write.start < 0)
                {
                    // Unknown clobber: keep moves across this leaf.
                    ++graph.barrierSeq;
                    graph.resetsBefore.push_back(graph.resetsBefore.back() + 1);
                    continue;
                }

                // Invalidate only the written lanes. Record the leaf as a
                // clobber, never its wrapped instruction as a removable move.
                for(auto i = *write.start;
                    static_cast<size_t>(i) < graph.sgpr.size() && i - *write.start < write.count;
                    ++i)
                    graph.sgpr[i].push_back({item, graph.barrierSeq, Graph::Kind::Instr, false, true});
            }
        }
    }

    Graph resolveRegistersAndBuildGraph(std::shared_ptr<Module> module, int vgprMax, int sgprMax)
    {
        RegBindings    assignmentDict;
        LeafSgprWrites leafSgprWrites;
        _convertTextVariablesToRegisters(module, assignmentDict, &leafSgprWrites);

        Graph graph;
        graph.vgprSize = vgprMax;
        graph.sgpr     = std::vector<std::vector<Graph::Entry>>(sgprMax);
        graph.mgprSize = 1;
        size_t nextLeaf = 0;
        _recordGraph(module, graph, leafSgprWrites, nextLeaf);
        return graph;
    }

    void _removeDuplicateAssignmentGPR(Graph& graph)
    {
        auto& graphRef = graph.sgpr;
        for(size_t idx = 0; idx < graphRef.size(); ++idx)
        {
            std::optional<InstructionInput> assignValue = std::nullopt;
            int                             prevSeq     = 0;
            for(auto& entry : graphRef[idx])
            {
                if(graph.resetsBefore[entry.barrierSeq] != graph.resetsBefore[prevSeq])
                    assignValue = std::nullopt;
                prevSeq = entry.barrierSeq;
                if(entry.kind == Graph::Kind::Reset)
                {
                    assignValue = std::nullopt;
                }
                else if(entry.kind == Graph::Kind::SMov)
                {
                    auto  smov     = std::static_pointer_cast<SMovB32>(entry.item);
                    auto& dst      = *smov->dst;
                    auto& gprValue = smov->srcs[0];
                    // Special-register moves (EXEC, VCC, etc.) remain intact.
                    // They can appear here through an ordinary SGPR source.
                    if(auto gpr = dynamic_cast<RegisterContainer*>(&dst))
                    {
                        if(gpr->regIdx == idx && gprValue == assignValue)
                        {
                            if(!smov->comment.empty())
                            {
                                auto comment = smov->comment + " (dup assign opt.)";
                                auto newItem = std::make_shared<TextBlock>(slash50(comment));
                                auto module  = dynamic_cast<Module*>(smov->parent);
                                module->replaceItem(smov, newItem);
                            }
                            else
                            {
                                auto module = dynamic_cast<Module*>(smov->parent);
                                module->removeItem(smov);
                            }
                        }
                    }
                    assignValue = gprValue;
                }
                else if(entry.kind == Graph::Kind::Instr && entry.dstHit)
                {
                    assignValue = std::nullopt;
                }
            }
        }
    }

    void removeDuplicateAssignment(Graph& graph)
    {
        _removeDuplicateAssignmentGPR(graph);
    }
} // namespace rocisa
