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

#include "instruction/common.hpp"
#include "pass.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <iterator>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocisa
{
    // param name -> param value
    using MacroParam  = std::tuple<std::string, std::string>;
    using MacroParams = std::vector<MacroParam>;
    using MacroEntry  = std::pair<std::shared_ptr<const Macro>, MacroParams>;
    using MacroTable  = std::unordered_map<std::string, MacroEntry>;

    static void extractMacro(MacroTable& macros, std::shared_ptr<const Macro> macro)
    {
        static const std::regex argPattern("([^=:]+)(?::req)?=?(\\w+)?");
        MacroParams params;
        params.reserve(macro->macro->args.size());
        std::smatch match;
        for(const auto& arg : macro->macro->args)
        {
            const auto& argStr = std::get<std::string>(arg);
            std::regex_match(argStr, match, argPattern);
            params.emplace_back(match[1].str(),
                                match.size() > 2 ? match[2].str() : std::string());
        }
        macros.try_emplace(macro->macro->name,
                           std::move(macro),
                           std::move(params));
    }

    static bool collectMacros(const Module&                      module,
                              MacroTable&                        macros,
                              std::unordered_set<const Module*>& dirtyMods)
    {
        // A dirty module is recorded only after its first depth-first scan completes.
        if(!dirtyMods.empty() && dirtyMods.contains(&module))
            return true;

        bool dirty = false;
        for(const auto& item : module.items())
        {
            if(auto subModule = dynamic_cast<const Module*>(item.get()))
            {
                if(collectMacros(*subModule, macros, dirtyMods))
                    dirty = true;
            }
            else if(auto macro = dynamic_cast<const Macro*>(item.get()))
            {
                if(macros.find(macro->macro->name) == macros.end())
                    extractMacro(macros, std::shared_ptr<const Macro>(item, macro));
                dirty = true;
            }
            else if(dynamic_cast<const MacroInstruction*>(item.get()))
            {
                dirty = true;
            }
        }
        if(dirty)
            dirtyMods.insert(&module);
        return dirty;
    }

    // Replace whole-word occurrences of `needle` with `replacement` in `str`
    static void replaceWholeWord(std::string&       str,
                                 const std::string& needle,
                                 const std::string& replacement)
    {
        size_t pos = 0;
        while((pos = str.find(needle, pos)) != std::string::npos)
        {
            size_t endPos = pos + needle.size();
            bool boundaryBefore = (pos == 0)
                                  || !(std::isalnum(static_cast<unsigned char>(str[pos - 1]))
                                       || str[pos - 1] == '_');
            bool boundaryAfter = (endPos >= str.size())
                                 || !(std::isalnum(static_cast<unsigned char>(str[endPos]))
                                      || str[endPos] == '_');
            if(boundaryBefore && boundaryAfter)
            {
                str.replace(pos, needle.size(), replacement);
                pos += replacement.size();
            }
            else
            {
                pos = endPos;
            }
        }
    }

    // Evaluate .if / .elseif conditions inside macro bodies
    static bool evalMacroCondition(const std::string& value, const MacroParams& params)
    {
        static const std::regex tokenPattern("\\\\([^=\\s]+)|\\w+|==|!=|&&");
        std::sregex_iterator it(value.begin(), value.end(), tokenPattern);
        std::sregex_iterator end;

        std::string      lhs, rhs, op, val;
        int              tokenIdx = 0;
        bool             result   = false;
        std::vector<int> results;

        while(it != end)
        {
            std::smatch match = *it;
            val = match.str(0);
            if(val[0] == '\\')
            {
                auto var     = match.str(1);
                auto find_it = std::find_if(
                    params.begin(), params.end(), [&var](auto& p) {
                        return std::get<0>(p) == var;
                    });
                assert(find_it != params.end() && "unknown macro argument in condition");
                val = std::get<1>(*find_it);
            }

            // tokenIdx is a position in the repeating lhs, operator, rhs, && pattern:
            //   token:     \useGR  ==  0  &&  \usePLR  ==  1
            //   tokenIdx:     0     1  2   3      0     1  2
            // Case 2 evaluates each comparison and appends 0 or 1 to results.
            // Case 3 inserts 2 as an && marker between comparison results.
            // With both macro arguments zero, results is [1, 2, 0] (true && false).
            // The loop below combines a later result only after an && marker.
            // Without those markers, [1, 0] would return true: both comparisons
            // are evaluated, but the second result is never combined with the first.
            switch(tokenIdx)
            {
            case 0: lhs = val; break;
            case 1: op = val; break;
            case 2:
                rhs = val;
                if(op == "==")
                    result = (lhs == rhs);
                else if(op == "!=")
                    result = (lhs != rhs);
                else
                    assert(false && "unknown macro condition operator");
                results.push_back(result ? 1 : 0);
                break;
            case 3:
                assert(val == "&&" && "unknown macro logical operator");
                results.push_back(2); // sentinel for &&
                break;
            }
            tokenIdx = (tokenIdx + 1) % 4;
            ++it;
        }

        result = results.front();
        for(size_t i = 1; i < results.size(); i++)
        {
            if(results[i] == 2)
            {
                result = result & results[i + 1];
                i++;
            }
        }
        return result;
    }

    // Replace \paramName with the argument value in a string operand
    static std::string substituteStringParam(const std::string& str,
                                             const MacroParams& params)
    {
        std::string result = str;
        for(auto& [name, value] : params)
        {
            std::string needle = "\\" + name;
            replaceWholeWord(result, needle, value);
        }
        return result;
    }

    // Substitute macro params in a RegisterContainer's symbolic name
    static void substituteRegisterParam(RegisterContainer& reg, const MacroParams& params)
    {
        if(!reg.isMacro || !reg.regName)
            return;

        auto nameStr = reg.regName->toString();

        for(auto& [paramName, paramValue] : params)
        {
            // Strip register type prefix (vgpr→v, sgpr→s) from param name
            // to match how regName stores it: param "vgprDstIdx" → regName "DstIdx"
            std::string stripped;
            if(paramName.size() > 4
               && (paramName.substr(0, 4) == "vgpr" || paramName.substr(0, 4) == "sgpr"
                   || paramName.substr(0, 4) == "mgpr"))
                stripped = paramName.substr(4);
            else
                stripped = paramName;

            replaceWholeWord(nameStr, stripped, paramValue);
        }

        reg.isMacro = false;

        // Strip register type prefix from substituted value (e.g. "v5" → "5")
        // Try full prefix first ("vgpr") since toString() adds regType+"gpr",
        // then fall back to single-letter prefix ("v") for numeric values like "v5".
        std::string fullPrefix = reg.regType + "gpr";
        if(nameStr.size() > fullPrefix.size()
           && nameStr.substr(0, fullPrefix.size()) == fullPrefix)
            nameStr = nameStr.substr(fullPrefix.size());
        else if(nameStr.size() > reg.regType.size()
                && nameStr.substr(0, reg.regType.size()) == reg.regType)
            nameStr = nameStr.substr(reg.regType.size());

        // Try to evaluate as integer index or simple expression like "1+1"
        try
        {
            size_t plusPos = nameStr.find('+');
            if(plusPos != std::string::npos)
            {
                reg.regIdx = std::stoi(nameStr.substr(0, plusPos))
                             + std::stoi(nameStr.substr(plusPos + 1));
            }
            else
            {
                reg.regIdx = std::stoi(nameStr);
            }
            reg.regName.reset();
        }
        catch(...)
        {
            reg.regName = RegName(nameStr);
        }
    }

    // Substitute macro params in a single InstructionInput
    static InstructionInput substituteInput(const InstructionInput& input,
                                            const MacroParams&      params)
    {
        return std::visit(
            [&params](auto&& arg) -> InstructionInput {
                using T = std::decay_t<decltype(arg)>;
                if constexpr(std::is_same_v<T, std::string>)
                {
                    return substituteStringParam(arg, params);
                }
                else if constexpr(std::is_same_v<T, std::shared_ptr<rocisa::Container>>)
                {
                    auto cloned = arg->clone();
                    if(auto reg = std::dynamic_pointer_cast<RegisterContainer>(cloned))
                    {
                        substituteRegisterParam(*reg, params);
                        return std::static_pointer_cast<Container>(reg);
                    }
                    return cloned;
                }
                else
                {
                    return arg;
                }
            },
            input);
    }

    // Substitute all dst/src operands of a CommonInstruction
    static void substituteCommonInst(CommonInstruction& inst, const MacroParams& params)
    {
        if(inst.dst)
            if(auto reg = std::dynamic_pointer_cast<RegisterContainer>(inst.dst))
                substituteRegisterParam(*reg, params);

        if(inst.dst1)
            if(auto reg = std::dynamic_pointer_cast<RegisterContainer>(inst.dst1))
                substituteRegisterParam(*reg, params);

        for(auto& src : inst.srcs)
            src = substituteInput(src, params);

        inst.comment = substituteStringParam(inst.comment, params);
    }

    // Clone an instruction and substitute macro params in its operands
    static std::shared_ptr<Item> cloneAndSubstitute(const Instruction& inst,
                                                   const MacroParams& params)
    {
        auto cloned = inst.clone();
        if(auto common = dynamic_cast<CommonInstruction*>(cloned.get()))
            substituteCommonInst(*common, params);
        return cloned;
    }

    static void expandMacroBody(std::vector<std::shared_ptr<Item>>&        output,
                                const std::vector<std::shared_ptr<Item>>& macroItems,
                                const MacroParams&                       params,
                                std::vector<bool>&                       branch)
    {
        for(const auto& item : macroItems)
        {
            if(auto subModule = dynamic_cast<const Module*>(item.get()))
            {
                expandMacroBody(output, subModule->items(), params, branch);
            }
            else if(auto valueIf = dynamic_cast<const ValueIf*>(item.get()))
            {
                branch.push_back(branch.back()
                                 && evalMacroCondition(valueIf->value, params));
            }
            else if(auto valueElseIf = dynamic_cast<const ValueElseIf*>(item.get()))
            {
                bool ifTaken = branch.back();
                branch.pop_back();
                branch.push_back(!ifTaken
                                 && evalMacroCondition(valueElseIf->value, params));
            }
            else if(dynamic_cast<const ValueEndif*>(item.get()))
            {
                branch.pop_back();
            }
            else if(auto instruction = dynamic_cast<const Instruction*>(item.get()))
            {
                if(branch.back())
                    output.push_back(cloneAndSubstitute(*instruction, params));
            }
            else
            {
                assert(false && "macroToInstruction: unexpected item type in macro body");
            }
        }
    }

    static void macroToInstructionImpl(Module&                            container,
                                       const MacroTable&                  macros,
                                       std::unordered_set<const Module*>& dirtyMods)
    {
        auto& items = container.itemList;
        std::vector<std::shared_ptr<Item>> newItems;
        std::optional<size_t> rebuildStart;
        try
        {
            for(size_t i = 0; i < items.size(); i++)
            {
                auto& item = items[i];
                if(auto subModule = dynamic_cast<Module*>(item.get()))
                {
                    if(dirtyMods.find(subModule) != dirtyMods.end())
                        macroToInstructionImpl(*subModule, macros, dirtyMods);
                }
                else if(auto macroInst = dynamic_cast<const MacroInstruction*>(item.get());
                        macroInst || dynamic_cast<const Macro*>(item.get()))
                {
                    std::vector<std::shared_ptr<Item>> expanded;
                    if(macroInst)
                    {
                        auto it = macros.find(macroInst->name);
                        assert(it != macros.end()
                               && "macroToInstruction: MacroInstruction references undefined macro");
                        const auto& [macro, defaults] = it->second;
                        MacroParams params = defaults;
                        for(size_t arg = 0; arg < macroInst->args.size(); arg++)
                            std::get<1>(params.at(arg))
                                = InstructionInputToString(macroInst->args[arg]);

                        std::vector<bool> branch = {true};
                        expandMacroBody(expanded, macro->items(), params, branch);
                        for(auto& inst : expanded)
                            inst->parent = &container;
                    }

                    if(!rebuildStart && expanded.size() == 1)
                    {
                        item = std::move(expanded[0]);
                        continue;
                    }

                    if(!rebuildStart)
                    {
                        newItems.reserve(items.size() + expanded.size());
                        rebuildStart = i;
                        std::move(items.begin(), items.begin() + i, std::back_inserter(newItems));
                    }
                    newItems.insert(newItems.end(),
                                    std::make_move_iterator(expanded.begin()),
                                    std::make_move_iterator(expanded.end()));
                    continue;
                }

                // Keep the original suffix intact until the rebuild succeeds.
                if(rebuildStart)
                    newItems.push_back(item);
            }
        }
        catch(...)
        {
            if(rebuildStart)
                std::move(newItems.begin(), newItems.begin() + *rebuildStart, items.begin());
            throw;
        }

        if(rebuildStart)
            items = std::move(newItems);
        dirtyMods.erase(&container);
    }

    void macroToInstruction(std::shared_ptr<Module>& module)
    {
        MacroTable macros;
        std::unordered_set<const Module*> dirtyMods;
        collectMacros(*module, macros, dirtyMods);
        if(macros.empty())
            return;
        macroToInstructionImpl(*module, macros, dirtyMods);
    }
} // namespace rocisa
