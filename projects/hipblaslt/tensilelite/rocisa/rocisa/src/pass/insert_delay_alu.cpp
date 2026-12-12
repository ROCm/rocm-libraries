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

#include "code.hpp"
#include "enum.hpp"
#include "instruction/common.hpp"

#include <array>
#include <map>
#include <unordered_map>
#include <vector>

namespace rocisa
{
    static const std::unordered_map<DelayALUType, unsigned> aluDepMax = {
        // the maximum number of VALU instructions that can be encoded in a delay ALU instruction
        {DelayALUType::VALU, 4},
        // the maximum number of SALU instructions that can be counted backwards from the current instruction
        {DelayALUType::SALU, 1},
        // the maximum number of TRANS instructions that can encode in an s_delay_alu instruction
        {DelayALUType::TRANS, 3},
        // default case for other types of instructions
        {DelayALUType::OTHER, 0},
    };

    static const unsigned SKIP_MAX = 5;

    using _Hash  = decltype([](std::shared_ptr<RegisterContainer> ptr) { return ptr->hash(); });
    using _Equal = decltype([](const std::shared_ptr<RegisterContainer>& a,
                               const std::shared_ptr<RegisterContainer>& b) { return *a == *b; });

    // TODO: If there are enough cycles between dependent instructions, inserting a delay ALU may not be necessary.
    struct DelayInfo
    {
        DelayALUType type;
        unsigned     type_count;
        unsigned     total_count;
    };

    static DelayALUType _getDelayAluType(const std::shared_ptr<Instruction>& inst)
    {
        auto preStr = inst->preStr();
        if(!preStr.compare(0, 4, "v_s_"))
        {
            return DelayALUType::TRANS;
        }
        else if(!preStr.compare(0, 2, "v_"))
        {
            return DelayALUType::VALU;
        }
        else if(!preStr.compare(0, 2, "s_"))
        {
            return DelayALUType::SALU;
        }

        return DelayALUType::OTHER;
    }

    // Call fn on each destination register of inst.
    template <typename Fn>
    static void _forEachDstReg(const std::shared_ptr<Instruction>& inst, Fn&& fn)
    {
        if(auto commonInst = std::dynamic_pointer_cast<CommonInstruction>(inst))
        {
            if(auto dst = std::dynamic_pointer_cast<RegisterContainer>(commonInst->dst))
                fn(dst);
            if(auto dst1 = std::dynamic_pointer_cast<RegisterContainer>(commonInst->dst1))
                fn(dst1);
        }
        else if(auto compositeInst = std::dynamic_pointer_cast<CompositeInstruction>(inst))
        {
            if(auto dst = std::dynamic_pointer_cast<RegisterContainer>(compositeInst->dst))
                fn(dst);
        }
    }

    // Call fn on each source register of inst.
    template <typename Fn>
    static void _forEachSrcReg(const std::shared_ptr<Instruction>& inst, Fn&& fn)
    {
        const std::vector<InstructionInput>* instInputs = nullptr;
        if(auto commonInst = dynamic_cast<const CommonInstruction*>(inst.get()))
            instInputs = &commonInst->srcs;
        else if(auto compositeInst = dynamic_cast<const CompositeInstruction*>(inst.get()))
            instInputs = &compositeInst->srcs;
        if(!instInputs)
            return;

        for(const auto& src : *instInputs)
        {
            if(auto ptr = std::get_if<std::shared_ptr<Container>>(&src))
            {
                if(auto reg = std::dynamic_pointer_cast<RegisterContainer>(*ptr))
                    fn(reg);
            }
        }
    }

    static void _insertDelayAlu(std::shared_ptr<Module> module)
    {
        // recursively process each submodule to insert delay ALU instructions
        for(const auto& item : module->items())
        {
            if(auto submodule = std::dynamic_pointer_cast<Module>(item))
            {
                _insertDelayAlu(submodule);
            }
        }

        auto& items = module->items();
        if(items.size() < 2)
        {
            return; // no need to insert delay ALU
        }

        std::unordered_map<std::shared_ptr<RegisterContainer>, size_t, _Hash, _Equal>
                                                     last_dst_inst_idx;
        std::vector<DelayInfo>                       inst_idx_delay_info(items.size());
        std::array<DelayInfo, 4>                     delay_info{};
        std::map<size_t, std::shared_ptr<SDelayAlu>> dep_idxs;
        unsigned                                     total_count = 0;
        for(size_t i = 0; i < items.size(); ++i)
        {
            auto& item = items[i];

            auto inst = std::dynamic_pointer_cast<Instruction>(item);
            if(!inst)
            {
                continue;
            }

            DelayALUType alu_type   = _getDelayAluType(inst);
            auto&        type_count = delay_info[static_cast<int>(alu_type)].type_count;
            ++type_count;
            ++total_count;
            inst_idx_delay_info[i] = DelayInfo{alu_type, type_count, total_count};

            // TODO: confirm this is best strategy
            // Depend on the source written last. If any source has no earlier writer in this
            // module, do not insert a delay.
            bool   hasSrc       = false;
            bool   hasUnwritten = false;
            size_t last_idx     = 0;
            _forEachSrcReg(inst, [&](const std::shared_ptr<RegisterContainer>& src) {
                auto it = last_dst_inst_idx.find(src);
                if(it == last_dst_inst_idx.end())
                    hasUnwritten = true;
                else if(!hasSrc || it->second > last_idx)
                    last_idx = it->second;
                hasSrc = true;
            });

            do
            {
                if(!hasSrc || hasUnwritten)
                {
                    break;
                }

                auto dep_alu_type = inst_idx_delay_info[last_idx].type;
                auto inst_cnt     = delay_info[static_cast<int>(dep_alu_type)].type_count
                                - inst_idx_delay_info[last_idx].type_count;
                if(inst_cnt > aluDepMax.at(dep_alu_type))
                {
                    break;
                }

                int skip_cnt = -1;
                // if(!dep_idxs.empty())
                // {
                //     skip_cnt = total_count
                //                - inst_idx_delay_info[dep_idxs.rbegin()->first].total_count - 1;
                // }

                // If there are no dependencies or the last dependency is already set, we can insert a new delay ALU
                if(skip_cnt < 0 || skip_cnt >= SKIP_MAX || dep_idxs.rbegin()->second->hasInstID1())
                {
                    dep_idxs[i] = std::make_shared<SDelayAlu>(dep_alu_type, inst_cnt);
                    break;
                }

                // // pack the current instruction into last delay ALU
                // dep_idxs.rbegin()->second->setInstID1(skip_cnt, dep_alu_type, inst_cnt);
            } while(false);

            _forEachDstReg(inst, [&](const std::shared_ptr<RegisterContainer>& dst) {
                last_dst_inst_idx[dst] = i;
            });
        }

        for(auto it = dep_idxs.rbegin(); it != dep_idxs.rend(); ++it)
        {
            auto [idx, inst] = *it;
            module->add(inst, idx);
        }
    }

    void insertDelayAlu(std::shared_ptr<Module> module)
    {
        if(!capOrDefault(rocIsa::getInstance().getAsmCaps(), "s_delay_alu"))
        {
            return;
        }

        _insertDelayAlu(module);
    }
} // namespace rocisa
