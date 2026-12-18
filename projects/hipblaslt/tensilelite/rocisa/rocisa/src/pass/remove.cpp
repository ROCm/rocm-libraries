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
#include "instruction/branch.hpp"
#include "instruction/common.hpp"
#include "pass.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace rocisa
{
    // Keyed groups kept in first-appearance order: the de-dup tail below emits the
    // surviving functions in iteration order, so an unordered container would make
    // the emitted activation-function order depend on the hash seed.
    using ActFuncGroups = std::vector<std::pair<std::string, std::vector<std::shared_ptr<Module>>>>;

    std::vector<std::shared_ptr<Module>>& _actFuncGroup(ActFuncGroups&      groups,
                                                        const std::string& name)
    {
        for(auto& [key, mods] : groups)
        {
            if(key == name)
                return mods;
        }
        groups.emplace_back(name, std::vector<std::shared_ptr<Module>>{});
        return groups.back().second;
    }

    static void _findActFuncImpl(Module& module, ActFuncGroups& modFunc)
    {
        for(const auto& item : module.items())
        {
            if(auto* mod = dynamic_cast<Module*>(item.get()))
            {
                if(mod->name.find("ActFunc_VW") != std::string::npos)
                {
                    _actFuncGroup(modFunc, mod->name).emplace_back(item, mod);
                }
                else
                {
                    _findActFuncImpl(*mod, modFunc);
                }
            }
        }
    }

    ActFuncGroups _findActFunc(std::shared_ptr<Module> module)
    {
        ActFuncGroups modFunc;
        _findActFuncImpl(*module, modFunc);
        return modFunc;
    }

    static void _replaceActBranchLabelImpl(Module&                         module,
                                           const std::vector<std::string>& labels,
                                           std::ptrdiff_t                  numUnderScores,
                                           std::string_view                lastPostfix)
    {
        for(const auto& item : module.items())
        {
            if(auto* mod = dynamic_cast<Module*>(item.get()))
            {
                if(mod->name.find("InsertActFuncCallAddrCalc") == std::string::npos)
                {
                    _replaceActBranchLabelImpl(*mod, labels, numUnderScores, lastPostfix);
                    continue;
                }

                bool replaceLabel = false;
                for(const auto& inst : mod->items())
                {
                    if(auto* addInst = dynamic_cast<SAddI32*>(inst.get());
                       addInst && addInst->comment == "target branch offset"
                       && !addInst->srcs.empty())
                    {
                        auto namePtr = std::get_if<std::string>(&addInst->srcs[0]);
                        if(!namePtr)
                            continue;
                        const std::string& name = *namePtr;
                        if(std::find(labels.begin() + 1, labels.end(), name) != labels.end())
                        {
                            replaceLabel = true;
                            break;
                        }
                    }
                }
                if(!replaceLabel)
                    continue;

                // A matching target selects the whole call-address module for rewriting.
                for(const auto& inst : mod->items())
                {
                    if(auto* addInst = dynamic_cast<SAddI32*>(inst.get());
                       addInst && addInst->comment == "target branch offset"
                       && !addInst->srcs.empty())
                    {
                        auto namePtr = std::get_if<std::string>(&addInst->srcs[0]);
                        if(!namePtr)
                            continue;
                        const std::string& name  = *namePtr;
                        auto               numUS = std::count(name.begin(), name.end(), '_');
                        if(numUnderScores != numUS && numUnderScores != numUS - 1)
                            throw std::runtime_error("Incorrect Activation Label");

                        auto        prefix = std::string_view(name).substr(0, name.rfind('_'));
                        std::string updatedName;
                        if(numUnderScores == numUS)
                        {
                            updatedName.reserve(prefix.size() + 1 + lastPostfix.size());
                            updatedName += prefix;
                            updatedName += '_';
                            updatedName += lastPostfix;
                        }
                        else
                        {
                            updatedName = prefix;
                        }
                        addInst->srcs[0] = std::move(updatedName);
                    }
                }
            }
            else if(auto* swappc = dynamic_cast<SSwapPCB64*>(item.get()))
            {
                for(auto& callee : swappc->calleeFuncs)
                {
                    if(std::find(labels.begin() + 1, labels.end(), callee) != labels.end())
                        callee = labels[0];
                }
            }
        }
    }

    void _replaceActBranchLabel(std::shared_ptr<Module>         module,
                                const std::vector<std::string>& labels)
    {
        if(labels.size() < 2)
            return;

        const std::string& labelFirst     = labels[0];
        auto              numUnderScores = std::count(labelFirst.begin(), labelFirst.end(), '_');
        auto lastPostfix = std::string_view(labelFirst).substr(labelFirst.rfind('_') + 1);
        _replaceActBranchLabelImpl(*module, labels, numUnderScores, lastPostfix);
    }

    void _removeDuplicatedActivationFunctions(std::shared_ptr<Module> module)
    {
        auto modFunc    = _findActFunc(module);
        auto moduleLast = std::make_shared<Module>("AddToLast");
        for(auto& [key, mlist] : modFunc)
        {
            if(mlist.size() > 1)
            {
                std::vector<std::string> labels;
                for(auto ml : mlist)
                {
                    if(auto mod = std::dynamic_pointer_cast<Module>(ml))
                    {
                        auto        mod2      = std::dynamic_pointer_cast<Module>(mod->items()[0]);
                        auto        label     = std::dynamic_pointer_cast<Label>(mod2->items()[0]);
                        std::string labelName = label->getLabelName();
                        labels.push_back(labelName);
                        auto mod3 = dynamic_cast<Module*>(mod->parent);
                        mod3->removeItem(mod);
                    }
                }
                // Avoid using deepcopy
                moduleLast->add(mlist[0]);

                _replaceActBranchLabel(module, labels);
            }
        }
        if(!moduleLast->items().empty())
        {
            module->add(moduleLast);
            module->addT<SEndpgm>();
        }
    }

    // Basic functions for generating the module name
    inline std::string
        _getModuleName(const char* name, int gwvw, int sgpr, int tmpVgpr, int tmpSgpr)
    {
        return std::string(name) + "_VW" + std::to_string(gwvw) + "_Sgpr" + std::to_string(sgpr)
               + "_Tmp" + std::to_string(tmpVgpr) + "_" + std::to_string(tmpSgpr);
    }

    // Basic functions for generating the branch module name
    inline std::string _getBranchModuleName(const char* name)
    {
        return "Insert" + std::string(name) + "CallAddrCalc";
    }

    // Public functions
    std::string getActFuncModuleName(int gwvw, int sgpr, int tmpVgpr, int tmpSgpr)
    {
        return _getModuleName("ActFunc", gwvw, sgpr, tmpVgpr, tmpSgpr);
    }

    std::string getActFuncBranchModuleName()
    {
        return _getBranchModuleName("ActFunc");
    }

    void removeDuplicatedFunction(std::shared_ptr<Module> module)
    {
        _removeDuplicatedActivationFunctions(module);
    }
} // namespace rocisa
