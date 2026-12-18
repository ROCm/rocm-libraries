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
#include "instruction/mfma.hpp"
#include "pass.hpp"

#include <cstddef>
#include <optional>
#include <type_traits>
#include <typeinfo>

namespace rocisa
{
    namespace
    {
        RegisterContainer* _regParam(const std::shared_ptr<Container>& param)
        {
            return dynamic_cast<RegisterContainer*>(param.get());
        }

        RegisterContainer* _regParam(const InstructionInput& param)
        {
            const auto* container = std::get_if<std::shared_ptr<Container>>(&param);
            return container ? _regParam(*container) : nullptr;
        }

        RegisterContainer* _regParam(const std::shared_ptr<RegisterContainer>& param)
        {
            return param.get();
        }

        RegisterContainer* _regParam(int)
        {
            return nullptr;
        }

        RegisterContainer* _regParam(std::nullptr_t)
        {
            return nullptr;
        }

        // These families keep the direct traversal and final getParams() in operand order.
        template <typename Inst, typename Visitor>
        void _visitDirectRegParams(const Inst& inst, Visitor&& visit)
        {
            bool firstOfMultiple = inst.getParamCount() > 1;
            auto visitParam = [&](const auto& param) {
                visit(_regParam(param), firstOfMultiple);
                firstOfMultiple = false;
            };
            if constexpr(std::is_same_v<Inst, MFMAInstruction>)
                inst.template forEachParam<false>(visitParam);
            else
                inst.forEachParam(visitParam);
        }

        template <typename Visitor>
        void _visitRegParams(const std::vector<InstructionInput>& params, Visitor&& visit)
        {
            bool firstOfMultiple = params.size() > 1;
            for(const auto& param : params)
            {
                visit(_regParam(param), firstOfMultiple);
                firstOfMultiple = false;
            }
        }

        template <typename... Branches>
        bool _hasLabelOnlyParams(const BranchInstruction& inst)
        {
            static_assert((std::is_same_v<decltype(&Branches::getParams),
                                          decltype(&BranchInstruction::getParams)>
                           && ...));
            return ((typeid(inst) == typeid(Branches)) || ...);
        }

        template <typename Visitor>
        void _visitRegParams(const CommonInstruction& inst, Visitor&& visit)
        {
            _visitDirectRegParams(inst, visit);
        }

        template <typename Visitor>
        void _visitRegParams(const ReadWriteInstruction& inst, Visitor&& visit)
        {
            if(auto read = dynamic_cast<const MUBUFReadInstruction*>(&inst))
                return _visitDirectRegParams(*read, visit);
            if(auto store = dynamic_cast<const MUBUFStoreInstruction*>(&inst))
                return _visitDirectRegParams(*store, visit);
            if(auto load = dynamic_cast<const DSLoadInstruction*>(&inst))
                return _visitDirectRegParams(*load, visit);
            if(auto store = dynamic_cast<const DSStoreInstruction*>(&inst))
                return _visitDirectRegParams(*store, visit);
            if(auto load = dynamic_cast<const SMemLoadInstruction*>(&inst))
                return _visitDirectRegParams(*load, visit);
            if(auto store = dynamic_cast<const SMemStoreInstruction*>(&inst))
                return _visitDirectRegParams(*store, visit);
            if(auto read = dynamic_cast<const FLATReadInstruction*>(&inst))
                return _visitDirectRegParams(*read, visit);
            if(auto store = dynamic_cast<const FLATStoreInstruction*>(&inst))
                return _visitDirectRegParams(*store, visit);
            if(auto load = dynamic_cast<const GLOBALLoadInstruction*>(&inst))
                return _visitDirectRegParams(*load, visit);
            if(auto store = dynamic_cast<const GLOBALStoreInstruction*>(&inst))
                return _visitDirectRegParams(*store, visit);
            _visitRegParams(inst.getParams(), visit);
        }

        template <typename Visitor>
        void _visitRegParams(const Instruction& inst, Visitor&& visit)
        {
            if(auto common = dynamic_cast<const CommonInstruction*>(&inst))
                return _visitRegParams(*common, visit);
            if(auto mem = dynamic_cast<const ReadWriteInstruction*>(&inst))
                return _visitRegParams(*mem, visit);
            if(auto mfma = dynamic_cast<const MFMAInstruction*>(&inst))
                return _visitDirectRegParams(*mfma, visit);
            if(auto wait = dynamic_cast<const _SWaitCnt*>(&inst))
                return _visitDirectRegParams(*wait, visit);
            if(auto wait = dynamic_cast<const _SWaitCntVscnt*>(&inst))
                return _visitDirectRegParams(*wait, visit);
            if(auto nop = dynamic_cast<const SNop*>(&inst))
                return _visitDirectRegParams(*nop, visit);
            if(auto branch = dynamic_cast<const BranchInstruction*>(&inst))
            {
                if(auto swapPc = dynamic_cast<const SSwapPCB64*>(branch))
                    return _visitDirectRegParams(*swapPc, visit);
                if(auto setPc = dynamic_cast<const SSetPCB64*>(branch))
                    return _visitDirectRegParams(*setPc, visit);

                // Exact types keep the virtual fallback available to new branch variants.
                if(_hasLabelOnlyParams<BranchInstruction,
                                       SBranch,
                                       SCBranchSCC0,
                                       SCBranchSCC1,
                                       SAddPCI64_SIMM,
                                       SCBranchVCCNZ,
                                       SCBranchVCCZ,
                                       SCBranchExecZ,
                                       SCBranchExecNZ>(*branch))
                    return;
            }
            _visitRegParams(inst.getParams(), visit);
        }
    } // namespace

    // Find ".set AAAAA 0" and convert "s[AAAAA]" into "s0"
    static void _setName2RegNum(RegisterContainer*                    gpr,
                                std::unordered_map<std::string, int>& assignmentDict)
    {
        if(gpr->regIdx == -1 && gpr->regName)
        {
            std::string name = gpr->getRegNameWithType();
            int         num  = assignmentDict[name] + gpr->regName->getTotalOffsets();
            gpr->regIdx      = num;
        }
    }

    static void _convertTextVariablesToRegisters(const Module&                         module,
                                                 std::unordered_map<std::string, int>& assignmentDict)
    {
        for(const auto& item : module.items())
        {
            if(auto subModule = dynamic_cast<const Module*>(item.get()))
            {
                _convertTextVariablesToRegisters(*subModule, assignmentDict);
            }
            else if(auto inst = dynamic_cast<const Instruction*>(item.get()))
            {
                _visitRegParams(*inst, [&](RegisterContainer* reg, bool) {
                    if(reg)
                        _setName2RegNum(reg, assignmentDict);
                });
            }
            else if(auto regSet = dynamic_cast<const RegSet*>(item.get()))
            {
                int num = 0;
                if(regSet->ref)
                {
                    num = assignmentDict[*regSet->ref] + regSet->offset;
                }
                else
                {
                    num = *regSet->value;
                }
                assignmentDict[regSet->name] = num;
            }
        }
    }

    void convertTextVariablesToRegisters(std::shared_ptr<Module> module)
    {
        std::unordered_map<std::string, int> assignmentDict;
        _convertTextVariablesToRegisters(*module, assignmentDict);
    }

    // Classification used by _removeDuplicateAssignmentGPR, in its check order.
    static Graph::Kind _classifyItem(const Item* item)
    {
        if(dynamic_cast<const BranchInstruction*>(item) || dynamic_cast<const Label*>(item)
           || dynamic_cast<const MacroInstruction*>(item) || dynamic_cast<const _SWaitCnt*>(item)
           || dynamic_cast<const _SWaitCntVscnt*>(item))
            return Graph::Kind::Reset;
        if(dynamic_cast<const SMovB32*>(item))
            return Graph::Kind::SMov;
        if(dynamic_cast<const Instruction*>(item))
            return Graph::Kind::Instr;
        return Graph::Kind::Other;
    }

    static const RegisterContainer* _asSgpr(const RegisterContainer* reg)
    {
        return reg && reg->regType == "s" ? reg : nullptr;
    }

    void _pushSgprEntry(Graph&                       graph,
                       size_t                       i,
                       const std::shared_ptr<Item>& item,
                       Graph::Kind                  kind,
                       bool                         noOpt,
                       const RegisterContainer*     dst)
    {
        bool dstHit = kind == Graph::Kind::Instr && dst && (int)i >= dst->regIdx
                      && (int)i < dst->regIdx + dst->regNum;
        graph.sgpr[i].push_back({item, graph.barrierSeq, kind, noOpt, dstHit});
    }

    template <typename Inst>
    static void _addRegToGraph(const std::shared_ptr<Item>& item,
                               const Inst&                 inst,
                               Graph&                      graph,
                               bool                        noOpt)
    {
        bool                     classified = false;
        Graph::Kind              kind       = Graph::Kind::Other;
        const RegisterContainer* dst        = nullptr;
        _visitRegParams(inst, [&](RegisterContainer* regContainer, bool firstOfMultiple) {
            // The first operand is a destination candidate only when there is another operand.
            if(firstOfMultiple)
                dst = _asSgpr(regContainer);
            if(!regContainer || regContainer->regType == "acc")
                return;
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
                return;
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
                    kind       = noOpt ? Graph::Kind::Reset : _classifyItem(&inst);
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
        });
    }

    static void _recordGraph(const Module& module, Graph& graph)
    {
        for(const auto& item : module.items())
        {
            const auto* node = item.get();
            if(auto subModule = dynamic_cast<const Module*>(node))
            {
                _recordGraph(*subModule, graph);
            }
            else if(auto common = dynamic_cast<const CommonInstruction*>(node))
            {
                _addRegToGraph(item, *common, graph, module.isNoOpt());
            }
            else if(auto mem = dynamic_cast<const ReadWriteInstruction*>(node))
            {
                _addRegToGraph(item, *mem, graph, module.isNoOpt());
            }
            else if(auto macro = dynamic_cast<const MacroInstruction*>(node))
            {
                _addRegToGraph(item, *macro, graph, module.isNoOpt());
            }
            else if(dynamic_cast<const BranchInstruction*>(node) || dynamic_cast<const Label*>(node)
                    || dynamic_cast<const _SWaitCnt*>(node) || dynamic_cast<const _SWaitCntVscnt*>(node)
                    || dynamic_cast<const SEndpgm*>(node) || dynamic_cast<const SBarrier*>(node)
                    || dynamic_cast<const SNop*>(node) || dynamic_cast<const SSleep*>(node))
            {
                // Barriers apply to every sgpr.  Resetting ones are recorded
                // via resetsBefore; others only matter if they write an sgpr,
                // in which case they are pushed into every list as before.
                auto kind  = _classifyItem(node);
                bool reset = kind == Graph::Kind::Reset;
                if(kind == Graph::Kind::SMov)
                {
                    for(size_t i = 0; i < graph.sgpr.size(); ++i)
                        _pushSgprEntry(graph, i, item, kind, false, nullptr);
                }
                else if(kind == Graph::Kind::Instr)
                {
                    _visitRegParams(static_cast<const Instruction&>(*node),
                                    [&](RegisterContainer* reg, bool firstOfMultiple) {
                                        if(!firstOfMultiple)
                                            return;
                                        if(const auto* dst = _asSgpr(reg))
                                            for(size_t i = 0; i < graph.sgpr.size(); ++i)
                                                _pushSgprEntry(graph, i, item, kind, false, dst);
                                    });
                }
                graph.barrierSeq++;
                graph.resetsBefore.push_back(graph.resetsBefore.back() + (reset ? 1 : 0));
            }
        }
    }

    Graph buildGraph(std::shared_ptr<Module> module, int vgprMax, int sgprMax)
    {
        Graph graph;
        graph.vgprSize = vgprMax;
        graph.sgpr     = std::vector<std::vector<Graph::Entry>>(sgprMax);
        graph.mgprSize = 1;
        _recordGraph(*module, graph);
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
