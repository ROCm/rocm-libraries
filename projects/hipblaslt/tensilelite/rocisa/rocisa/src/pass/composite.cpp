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

#include "instruction/common.hpp"
#include "pass.hpp"

#include <algorithm>
#include <iterator>
#include <optional>

namespace rocisa
{
    template <typename T>
    static void compositeToInstructionTemplate(T& container)
    {
        auto& items = container.itemList;
        std::vector<std::shared_ptr<Item>> rebuilt;
        std::optional<size_t> rebuildStart;
        try
        {
            for(size_t i = 0; i < items.size(); ++i)
            {
                auto& item = items[i];
                if(auto compositeInstruction = dynamic_cast<CompositeInstruction*>(item.get()))
                {
                    LoweredInstructions lowered;
                    compositeInstruction->lowerInstructions(lowered);
                    if(lowered.count == 1)
                    {
                        lowered.single->parent = &container;
                        if(rebuildStart)
                            rebuilt.push_back(std::move(lowered.single));
                        else
                            item = std::move(lowered.single);
                        continue;
                    }

                    if(!rebuildStart)
                    {
                        rebuilt.reserve(items.size() + lowered.count);
                        rebuildStart = i;
                        std::move(items.begin(), items.begin() + i, std::back_inserter(rebuilt));
                    }
                    if(lowered.count >= 2)
                    {
                        for(auto& inst : lowered.many)
                            inst->parent = &container;
                        rebuilt.insert(rebuilt.end(),
                                       std::make_move_iterator(lowered.many.begin()),
                                       std::make_move_iterator(lowered.many.end()));
                    }
                    continue;
                }
                if(auto subModule = dynamic_cast<Module*>(item.get()))
                {
                    compositeToInstructionTemplate(*subModule);
                }
                else if(auto macro = dynamic_cast<Macro*>(item.get()))
                {
                    compositeToInstructionTemplate(*macro);
                }

                // Keep the original suffix intact until the rebuild succeeds.
                if(rebuildStart)
                    rebuilt.push_back(item);
            }
        }
        catch(...)
        {
            // Restore the moved prefix, including any completed in-place replacements.
            if(rebuildStart)
                std::move(rebuilt.begin(), rebuilt.begin() + *rebuildStart, items.begin());
            throw;
        }

        if(rebuildStart)
            items = std::move(rebuilt);
    }

    void compositeToInstruction(std::shared_ptr<Module>& module)
    {
        compositeToInstructionTemplate(*module);
    }
} // namespace rocisa
