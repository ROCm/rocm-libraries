// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Places a 32-bit v_nop directly after every tensor op.
//
// On architectures with the RequiresVNopAfterTensorOp arch cap, a 32-bit v_nop
// must be the next instruction after every tensor_load_to_lds and
// tensor_store_from_lds. "Next" means the next issued instruction: nothing that
// emits code (s_wait_*, s_delay_alu, s_nop, alignment padding, ...) may sit
// between the two. The v_nop is therefore added to the same module, as the item
// right after the tensor op, after every other pass that inserts instructions.

#include "code.hpp"
#include "instruction/common.hpp"
#include "instruction/mem.hpp"
#include "pass.hpp"

#include <memory>
#include <variant>

namespace rocisa
{
    namespace
    {
        bool isTensorOp(const std::shared_ptr<Item>& item)
        {
            return std::dynamic_pointer_cast<TensorLoadToLds>(item) != nullptr
                   || std::dynamic_pointer_cast<TensorStoreFromLds>(item) != nullptr;
        }

        // A VNop emits `count` v_nop lines, so any count >= 1 starts with a v_nop.
        bool isVNop(const std::shared_ptr<Item>& item)
        {
            auto vnop = std::dynamic_pointer_cast<VNop>(item);
            if(!vnop)
            {
                return false;
            }
            const auto params = vnop->getParams();
            if(params.empty())
            {
                return false;
            }
            const int* count = std::get_if<int>(&params[0]);
            return count != nullptr && *count >= 1;
        }

        int insertVNopAfterTensorOpImpl(const std::shared_ptr<Module>& module)
        {
            int inserted = 0;
            // Index-based walk: inserting shifts the items after the insertion point.
            for(size_t i = 0; i < module->itemList.size(); ++i)
            {
                const auto& item = module->itemList[i];
                if(auto submodule = std::dynamic_pointer_cast<Module>(item))
                {
                    inserted += insertVNopAfterTensorOpImpl(submodule);
                    continue;
                }
                if(!isTensorOp(item))
                {
                    continue;
                }
                // Idempotent: a tensor op that is already followed by a v_nop keeps it.
                if(i + 1 < module->itemList.size() && isVNop(module->itemList[i + 1]))
                {
                    ++i;
                    continue;
                }
                module->add(std::make_shared<VNop>(1, "next instruction after tensor op"),
                            static_cast<int>(i + 1));
                ++inserted;
                ++i; // skip the v_nop just added
            }
            return inserted;
        }
    } // namespace

    int insertVNopAfterTensorOp(std::shared_ptr<Module> module)
    {
        if(!module)
        {
            return 0;
        }
        return insertVNopAfterTensorOpImpl(module);
    }
} // namespace rocisa
