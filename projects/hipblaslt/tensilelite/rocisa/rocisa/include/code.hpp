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
#pragma once
#include "base.hpp"
#include "container.hpp"
#include "format.hpp"
#include "instruction/instruction.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>

// Carried by rocisa::LogicalLeaf below. Only a forward declaration: core rocisa
// headers stay decoupled from stinkytofu, and a shared_ptr to an incomplete type
// is fine for storage/copy/destroy. The full type is only needed where a leaf is
// actually built/consumed (the rocisa<->stinkytofu conversion glue).
namespace stinkytofu
{
    class LogicalInstruction;
}

namespace rocisa
{
    // Forward declaration so LogicalLeaf can keep a shared_ptr to the rocisa
    // instruction it replaced (transitional, see LogicalLeaf::rocisaInst). The
    // full definition lives in instruction/instruction.hpp, which includes this
    // header; a shared_ptr to an incomplete type is fine for storage/copy.
    struct Instruction;

    struct Label : public Item
    {
        std::variant<std::string, int> label;
        std::string                    comment;
        int                            alignment;

        Label(int label, const std::string& comment, int alignment = 1)
            : Item("")
            , label(label)
            , comment(comment)
            , alignment(alignment)
        {
        }

        Label(const std::string& label, const std::string& comment, int alignment = 1)
            : Item("")
            , label(label)
            , comment(comment)
            , alignment(alignment)
        {
        }

        Label(const std::variant<std::string, int>& label,
              const std::string&                    comment,
              int                                   alignment = 1)
            : Item("")
            , label(label)
            , comment(comment)
            , alignment(alignment)
        {
        }

        Label(const Label& other)
            : Item(other)
            , label(other.label)
            , comment(other.comment)
            , alignment(other.alignment)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<Label>(*this);
        }

        static std::string getFormatting(const std::variant<std::string, int>& label)
        {
            auto labelStr = std::visit(
                [](auto&& arg) -> std::string {
                    using T = std::decay_t<decltype(arg)>;
                    if constexpr(std::is_same_v<T, int>)
                    {
                        return std::to_string(arg);
                    }
                    else if constexpr(std::is_same_v<T, std::string>)
                    {
                        return arg;
                    }
                },
                label);
            return "label_" + labelStr;
        }

        std::string getLabelName() const
        {
            return getFormatting(label);
        }

        std::string toString() const override
        {
            std::string t = getLabelName() + ":";
            if(alignment > 1)
            {
                t = ".align " + std::to_string(alignment) + "\n" + t;
            }
            if(!comment.empty() && !rocIsa::getInstance().getOutputOptions().outputNoComment)
            {
                t += "  /// " + comment;
            }
            t += "\n";
            if(capOrDefault(getAsmCaps(), "HasVgprMSB"))
            {
                rocIsa::getInstance().setVgprMsb(-1);
            }
            return t;
        }
    };

    /*
    An unstructured block of text
    */
    struct TextBlock : public Item
    {
        std::string text;

        TextBlock(const std::string& text)
            : Item(text)
            , text(text)
        {
        }

        TextBlock(const TextBlock& other)
            : Item(other)
            , text(other.text)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<TextBlock>(*this);
        }

        std::string toString() const override
        {
            if(!rocIsa::getInstance().getOutputOptions().outputNoComment)
                return text;
            return "";
        }
    };

    /*
    Carrier leaf for an already-built StinkyTofu logical-IR instruction living
    inside a rocisa Module tree (the "mixed tree" of the rocisa -> logical IR
    migration).

    It is a real rocisa::Item, so the tree can hold it and the usual structural
    surgery (reorder / insert / remove / regroup) keeps working via the existing
    rocisa API. The rocisa -> logical converter recognizes it and passes the
    payload straight through instead of converting a rocisa instruction.

    A LogicalLeaf has ONLY a logical form: a tree that contains one must be
    lowered through the logical-IR path (LowerViaLogicalIR), never the direct
    rocisa -> asm path.
    */
    struct LogicalLeaf : public Item
    {
        std::shared_ptr<stinkytofu::LogicalInstruction> logicalInst;

        // Transitional (logical-IR migration): the original rocisa instruction
        // this leaf replaced. Kept ONLY so rocisa in-tree passes that predate the
        // logical IR -- notably insertDelayAlu -- can still treat a leaf as the
        // rocisa instruction it stands in for (reading preStr()/dst/src registers),
        // byte-identically to the lazy rocisa->logical path. Set by makeLogicalLeaf;
        // may be null for leaves built another way, in which case such passes skip
        // the leaf as before. Removed once those passes move onto the logical IR
        // and the rocisa instruction classes retire.
        std::shared_ptr<Instruction> rocisaInst;

        // Scheduler source-register seam (logical-IR migration, §2.3 -- the
        // register-operand part of the introspection seam). A matrix-mul leaf
        // (MFMA / SMFMA / MXMFMA) keeps NO rocisaInst: emission is a pure logical
        // node and sched_rocisa_view returns the leaf unchanged. But the Python
        // scheduler's hasDependency (KernelWriter) still needs the instruction's
        // SOURCE registers to test read/write overlap against an LDS load. This
        // vector carries exactly the operands that pre-flip rocisa exposed via
        // .a / .b (+ .metadata for SMFMA, + .mxsa / .mxsb for MXMFMA), in that
        // order, captured from the rocisa instruction the leaf replaced -- the
        // SAME RegisterContainers, so overlap stays byte-identical. These are
        // operand containers only (NOT the retired rocisa MFMAInstruction), used
        // solely for dependency analysis, never emission. Populated by
        // makeLogicalLeaf for matrix leaves; empty for every other leaf (whose
        // source operands are read via rocisaInst / sched_rocisa_view instead).
        std::vector<std::shared_ptr<RegisterContainer>> schedSrcRegs;

        // Arch the leaf was built for (logical-IR migration). Needed so a deep
        // copy (clone()) can rebuild an INDEPENDENT logical form from rocisaInst
        // via the same makeLogicalLeaf path -- see clone() below and cloneLeafDeep
        // in ToStinkyTofuUtils.cpp. Set by makeLogicalLeaf alongside rocisaInst;
        // the ISA triple plus the concrete stepping name (StinkyTofuArchName) that
        // resolveArchId() keys on, so arch-sensitive opcodes rebuild identically.
        std::array<int, 3> leafArch{};
        std::string        leafArchName;

        LogicalLeaf(std::shared_ptr<stinkytofu::LogicalInstruction> inst,
                    const std::string&                              name = "LogicalLeaf")
            : Item(name)
            , logicalInst(std::move(inst))
        {
        }

        LogicalLeaf(const LogicalLeaf& other) = default;

        // Deep clone (logical-IR migration). The wrapped LogicalInstruction is an
        // intrusive-list node (stinkytofu IRBase): a single node can live in only
        // ONE list position. The default copy ctor shares logicalInst by
        // shared_ptr, so two copies of a leaf (e.g. an unrolled loop body that is
        // deepcopy'd) would share one node; lowering links that node into each
        // copy's block and the second link steals it from the first, silently
        // dropping the instruction from the EARLIER copy (observed: the staggerU
        // wrapIter s_cmp_eq_u32 / s_cselect_b32 chain vanished from the first loop
        // body). clone() therefore gives the copy its own logical form, rebuilt
        // from rocisaInst via the makeLogicalLeaf path. Defined out-of-line in
        // ToStinkyTofuUtils.cpp because the rebuild needs the stinkytofu converter,
        // whose types are only forward-declared here.
        std::shared_ptr<Item> clone() const override;

        const std::shared_ptr<stinkytofu::LogicalInstruction>& logical() const
        {
            return logicalInst;
        }

        // Scheduler-introspection seam (logical-IR migration, Phase 2/3). The
        // leaf classifies itself from its own logical opcode via the opcode ->
        // classification table in ToStinkyTofuUtils.cpp (schedCategoryForOpcode,
        // etc.) -- the end-state source of truth, no rocisa needed. Defined
        // out-of-line there, where stinkytofu::LogicalInstruction is complete.
        // makeLogicalLeaf cross-checks each entry against the rocisa instruction
        // the leaf replaces (the oracle) until the table fully subsumes rocisa.
        SchedCategory  schedCategory() const override;
        SchedExactKind schedExactKind() const override;
        int            schedWeight() const override;

        // Logical opcode name of the wrapped instruction (e.g. "DSLoadB128",
        // "SWaitCnt", "SNop"), or "" if none. Exposed to Python so the
        // scheduler's fine-grained sched_is_* predicates can recognise a leaf
        // the same way they recognise the rocisa class it replaces. Defined
        // out-of-line in ToStinkyTofuUtils.cpp.
        std::string schedOpcodeName() const;

        // LDS memory-token accessors (logical-IR migration, Phase 3 §10.2 A).
        // An LDS read/write's mem token is set *after* construction
        // (Component._emitLdsRead: inst = LocalReadX(...); inst.setMemToken(...)),
        // and the token drives LDS dependency / barrier placement. A leaf must
        // accept that post-construction set and report it back, so these forward
        // to the wrapped logical instruction's ``memtoken`` field. rocisa
        // Instruction exposes the same setMemToken/getMemToken signature, so a
        // leaf is a drop-in for the ``inst.setMemToken(...)`` call site. Defined
        // out-of-line in ToStinkyTofuUtils.cpp (LogicalInstruction is complete there).
        void                          setMemToken(const std::shared_ptr<MemTokenData>& token);
        std::shared_ptr<MemTokenData> getMemToken() const;

        // GIR frame-action accessors (logical-IR migration). The GIR frame planner
        // (Lowering/gir_to_rocisa._stamp_action) stamps each memory/MFMA anchor via
        // item.setGirActionData(...) over the already-built module -- i.e. AFTER an
        // eager leaf was frozen at construction. A leaf must accept that same
        // post-construction call and forward the action onto its wrapped logical
        // instruction's ``giraction`` field (what ToStinkyAsmPass carries and
        // GirFrameAnalysis consumes); otherwise the leaf carries no action, the
        // frame contract's INCOMING edge finds its anchor ABSENT and
        // GirFrameAnalysis aborts. rocisa Instruction exposes the same signature, so
        // a leaf is a drop-in for the inst.setGirActionData(...) call site. Mirrors
        // onto rocisaInst too so clone() (cloneLeafDeep rebuilds the logical form
        // from rocisaInst, which re-derives giraction) stays faithful. Defined
        // out-of-line in ToStinkyTofuUtils.cpp (LogicalInstruction is complete there).
        void                           setGirActionData(uint64_t                      actionId,
                                                        uint64_t                      anchorAction,
                                                        GirActionKind                 kind,
                                                        const std::vector<GirAccess>& accesses);
        void                           clearGirActionData();
        std::shared_ptr<GirActionData> getGirActionData() const;

        // Mutable waitcnt accessors (logical-IR migration, §7.5 -- first MUTABLE
        // leaf). The hot-loop s_waitcnt is built with a placeholder dscnt, then
        // the scheduler rewrites waitCode.dscnt and appends to waitCode.comment
        // AFTER the leaf exists (KernelWriter._makeSubIterSchedule: KW:2002/2408/
        // 3054/3051). Every leaf before this was read-only; a waitcnt leaf must
        // instead accept post-construction mutation. Writes update the wrapped
        // logical instruction's swaitcnt[3] / comment (what the logical lowering
        // emits) AND mirror onto rocisaInst so clone() (cloneLeafDeep rebuilds
        // from rocisaInst) and sched_rocisa_view stay faithful. Defined
        // out-of-line in ToStinkyTofuUtils.cpp (LogicalInstruction is complete
        // there). Exposed to Python as the ``.dscnt`` / ``.comment`` properties so
        // a leaf is a drop-in for the rocisa SWaitCnt at those mutation sites.
        int         getWaitDscnt() const;
        void        setWaitDscnt(int v);
        std::string getLeafComment() const;
        void        setLeafComment(const std::string& c);

        std::string toString() const override
        {
            return name;
        }
    };

    std::vector<std::shared_ptr<Item>>
        cloneItemList(const std::vector<std::shared_ptr<Item>>& itemList);

    struct Module : public Item
    {
        std::vector<std::shared_ptr<Item>> itemList;
        std::shared_ptr<Container>         tempVgpr = nullptr;
        // Metadata-only callable marker for consumers that preserve function
        // boundaries (for example StinkyTofu). This does not affect toString().
        bool                               isCallable = false;
        std::string                        callableName;
        bool                               _isNoOpt;

        Module(const std::string& name = "")
            : Item(name)
            , _isNoOpt(false)
        {
        }

        Module(const Module& other)
            : Item(other)
            , tempVgpr(other.tempVgpr ? other.tempVgpr->clone() : nullptr)
            , isCallable(other.isCallable)
            , callableName(other.callableName)
            , _isNoOpt(other._isNoOpt)
        {
            itemList = cloneItemList(other.itemList);
            for(auto& item : itemList)
            {
                item->parent = this;
            }
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<Module>(*this);
        }

        void setParent()
        {
            for(auto& item : itemList)
            {
                item->parent = this;
                if(auto module = dynamic_cast<Module*>(item.get()))
                {
                    module->setParent();
                }
            }
        }

        void setNoOpt(bool noOpt)
        {
            _isNoOpt = noOpt;
        }

        bool isNoOpt() const
        {
            return _isNoOpt;
        }

        std::shared_ptr<Item> findNamedItem(const std::string& targetName) const
        {
            auto it = std::find_if(
                itemList.begin(), itemList.end(), [&targetName](const std::shared_ptr<Item>& item) {
                    return item->name == targetName;
                });
            return (it != itemList.end()) ? *it : nullptr;
        }

        void setInlineAsmPrintMode(bool mode)
        {
            for(auto& item : itemList)
            {
                if(auto module = dynamic_cast<Module*>(item.get()))
                {
                    module->setInlineAsmPrintMode(mode);
                }
                else if(auto instruction = dynamic_cast<Instruction*>(item.get()))
                {
                    instruction->setInlineAsm(mode);
                }
            }
        }

        std::string toString() const override
        {
            std::string s;
            for(const auto& item : itemList)
            {
                s += item->toString();
            }
            return s;
        }

        void addSpaceLine()
        {
            itemList.push_back(std::make_shared<TextBlock>("\n"));
        }

        const std::shared_ptr<Item> add(const std::shared_ptr<Item>& item, int pos = -1)
        {
            /*
                Add specified item to the list of items in the module.
                Item MUST be a Item (not a string) - can use
                addText(...)) to add a string.
                All additions to itemList should use this function.

                Returns item to facilitate one-line create/add patterns
            */
            if(item)
            {
                item->parent = this;
                if(pos == -1)
                {
                    itemList.push_back(item);
                }
                else
                {
                    itemList.insert(itemList.begin() + pos, item);
                }
            }
            return item;
        }

        template <typename T, typename... Args>
        const std::shared_ptr<Item> addT(Args&&... args)
        {
            auto item = std::make_shared<T>(std::forward<Args>(args)...);
            return add(item);
        }

        const void addItems(const std::vector<std::shared_ptr<Item>>& items)
        {
            for(const auto& item : items)
            {
                add(item);
            }
        }

        const std::shared_ptr<Module> appendModule(const std::shared_ptr<Module>& module)
        {
            /*
                Append items to module.
            */
            for(const auto& i : module->items())
            {
                add(i);
            }
            return module;
        }

        const std::shared_ptr<Module> addModuleAsFlatItems(const std::shared_ptr<Module>& module)
        {
            /*
                Add items to module.

                Returns items to facilitate one-line create/add patterns
            */
            for(const auto& i : module->flatitems())
            {
                add(i);
            }
            return module;
        }

        int findIndex(const std::shared_ptr<Item>& targetItem) const
        {
            auto it = std::find(itemList.begin(), itemList.end(), targetItem);
            return (it != itemList.end()) ? std::distance(itemList.begin(), it) : -1;
        }

        int findIndexByType(nb::object obj) const
        {
            for(size_t i = 0; i < itemList.size(); ++i)
            {
                nb::object itemobj = nb::cast(*itemList[i]);
                if(nb::isinstance(itemobj, obj))
                {
                    return i;
                }
            }
            return -1;
        }

        void addComment(const std::string& comment)
        {
            /*
                Convenience function to format arg as a comment and add TextBlock item
                This comment is a single line // MYCOMMENT
            */
            add(std::make_shared<TextBlock>(slash(comment)));
        }

        void addCommentAlign(const std::string& comment)
        {
            /*
                Convenience function to format arg as a comment and add TextBlock item
                This comment is a single line // MYCOMMENT with the same format as
                Instruction.
            */
            add(std::make_shared<TextBlock>(slash50(comment)));
        }

        void addComment0(const std::string& comment)
        {
            /*
                Convenience function to format arg as a comment and add TextBlock item
                This comment is a single line comment block
            */
            add(std::make_shared<TextBlock>(block(comment)));
        }

        void addComment1(const std::string& comment)
        {
            /*
                Convenience function to format arg as a comment and add TextBlock item
                This comment is a blank line followed by comment block
            */
            add(std::make_shared<TextBlock>(blockNewLine(comment)));
        }

        void addComment2(const std::string& comment)
        {
            add(std::make_shared<TextBlock>(block3Line(comment)));
        }

        /*
        Test code:
          mod1 = Code.Module("TopModule")
          mod2 = Code.Module("Module-lvl2")
          mod2.add(Code.Inst("bogusInst", "comments"))
          mod3 = Code.Module("Module-lvl3")
          mod3.add(Code.TextBlock("bogusTextBlock\nbogusTextBlock2\nbogusTextBlock3"))
          mod3.add(Code.GlobalReadInst("bogusGlobalReadInst", "comments"))
          mod2.add(mod3)
          mod1.add(mod2)
          mod1.add(Code.Inst("bogusInst", "comments"))
          mod1.add(mod2)

          print(mod1.prettyPrint())
        Output:
          Module "TopModule"
          |--Module "Module-lvl2"
          | |--Inst bogusInst                                          // comments
          | |--Module "Module-lvl3"
          | | |--TextBlock
          | | | |--bogusTextBlock
          | | | |--bogusTextBlock2
          | | | |--bogusTextBlock3
          | | |--GlobalReadInst bogusGlobalReadInst                                // comments
          |--Inst bogusInst                                          // comments
          |--Module "Module-lvl2"
          | |--Inst bogusInst                                          // comments
          | |--Module "Module-lvl3"
          | | |--TextBlock
          | | | |--bogusTextBlock
          | | | |--bogusTextBlock2
          | | | |--bogusTextBlock3
          | | |--GlobalReadInst bogusGlobalReadInst
        */
        std::string prettyPrint(const std::string& indent = "") const override
        {
            std::string ostream;
            ostream += indent + demangle(typeid(*this).name()) + " \"" + name + "\"\n";
            for(const auto& i : itemList)
            {
                ostream += i->prettyPrint(indent + "|--");
            }
            return ostream;
        }

        int countType(const nb::object& obj) const override
        {
            int count = 0;
            for(const auto& i : itemList)
            {
                count += i->countType(obj);
            }
            return count;
        }

        int countExactType(const std::type_info& targetType) const override
        {
            int count = static_cast<int>(typeid(*this) == targetType);
            for(const auto& i : itemList)
            {
                count += i->countExactType(targetType);
            }
            return count;
        }

        int count() const
        {
            int count = 0;
            for(const auto& i : itemList)
            {
                if(auto module = dynamic_cast<Module*>(i.get()))
                {
                    count += module->count();
                }
                else
                {
                    count += 1;
                }
            }
            return count;
        }

        std::shared_ptr<Item> getItem(const int index)
        {
            if(index >= itemList.size())
            {
                throw std::runtime_error("index out of range");
            }
            return itemList[index];
        }

        void setItem(const int index, const std::shared_ptr<Item>& items)
        {
            if(index >= itemList.size())
            {
                throw std::runtime_error("index out of range");
            }
            itemList[index] = items;
        }

        void setItems(const std::vector<std::shared_ptr<Item>>& items)
        {
            itemList = items;
        }

        const std::vector<std::shared_ptr<Item>>& items() const
        {
            return itemList;
        }

        const size_t itemsSize() const
        {
            return itemList.size();
        }

        /*
        Replace item from itemList.
        Items may be other Modules, TexBlock, or Inst
        */
        void replaceItem(const std::shared_ptr<Item>& srcItem, const std::shared_ptr<Item>& dstItem)
        {
            for(size_t index = 0; index < itemList.size(); ++index)
            {
                if(itemList[index] == srcItem)
                {
                    dstItem->parent = this;
                    itemList[index] = dstItem;
                    break;
                }
            }
        }

        /*
        Replace item from itemList, do nothing if
        exceed length of the itemList
        Items may be other Modules, TexBlock, or Inst
        */
        void replaceItemByIndex(size_t index, const std::shared_ptr<Item>& item)
        {
            if(index >= itemList.size())
            {
                return;
            }
            item->parent    = this;
            itemList[index] = item;
        }

        /*
        Remove item from itemList, remove the last element if
        exceed length of the itemList
        Items may be other Modules, TexBlock, or Inst
        */
        void removeItemByIndex(size_t index)
        {
            if(index >= itemList.size())
            {
                index = itemList.size() - 1;
            }
            itemList.erase(itemList.begin() + index);
        }

        void removeItem(const std::shared_ptr<Item>& item)
        {
            itemList.erase(std::remove(itemList.begin(), itemList.end(), item), itemList.end());
        }

        /*
        Remove items from itemList
        Items may be other Modules, TexBlock, or Inst
        */
        void removeItemsByName(const std::string& name)
        {
            itemList.erase(std::remove_if(itemList.begin(),
                                          itemList.end(),
                                          [&name](const std::shared_ptr<Item>& item) {
                                              return item->name == name;
                                          }),
                           itemList.end());
        }

        std::shared_ptr<Item> popFirstItem()
        {
            if(itemList.empty())
            {
                return nullptr;
            }
            auto item = itemList.front();
            itemList.erase(itemList.begin());
            return item;
        }

        std::vector<std::shared_ptr<Item>> popFirstNItems(size_t n)
        {
            std::vector<std::shared_ptr<Item>> items;
            if(n >= itemList.size())
            {
                items = std::move(itemList);
                itemList.clear();
            }
            else
            {
                items.insert(items.end(), itemList.begin(), itemList.begin() + n);
                itemList.erase(itemList.begin(), itemList.begin() + n);
            }
            return items;
        }

        std::vector<std::shared_ptr<Item>> flatitems() const
        {
            std::vector<std::shared_ptr<Item>> flatitems;
            for(const auto& i : itemList)
            {
                if(auto module = dynamic_cast<Module*>(i.get()))
                {
                    auto subitems = module->flatitems();
                    flatitems.insert(flatitems.end(), subitems.begin(), subitems.end());
                }
                else
                {
                    flatitems.push_back(i);
                }
            }
            return flatitems;
        }

        void addTempVgpr(const std::shared_ptr<Container>& vgpr)
        {
            tempVgpr = vgpr;
        }
    };

    struct ValueEndif : public Item
    {
        std::string comment;

        ValueEndif(const std::string& comment = "")
            : Item("ValueEndif")
            , comment(comment)
        {
        }

        std::string toString() const override
        {
            return formatStr(
                false, ".endif", comment, rocIsa::getInstance().getOutputOptions().outputNoComment);
        }
    };

    struct ValueIf : public Item
    {
        std::string value;

        ValueIf(const std::string& value)
            : Item("ValueIf")
            , value(value)
        {
        }

        std::string toString() const override
        {
            return ".if " + value + "\n";
        }
    };

    struct ValueElseIf : public Item
    {
        std::string value;

        ValueElseIf(const std::string& value)
            : Item("ValueElseIf")
            , value(value)
        {
        }

        std::string toString() const override
        {
            return ".elseif " + value + "\n";
        }
    };

    struct Macro : public Item
    {
        std::vector<std::shared_ptr<Item>> itemList;
        std::shared_ptr<MacroInstruction>  macro;

        Macro(const std::string& name, const std::vector<InstructionInput>& args)
            : Item(name)
        {
            macro = std::make_shared<MacroInstruction>(name, args);
        }

        Macro(const Macro& other)
            : Item(other)
            , macro(other.macro ? std::dynamic_pointer_cast<MacroInstruction>(other.macro->clone())
                                : nullptr)
        {
            itemList = cloneItemList(other.itemList);
            for(auto& item : itemList)
            {
                item->parent = this;
            }
        }

        std::shared_ptr<Item> add(const std::shared_ptr<Item>& item)
        {
            // This is a workaround
            if(dynamic_cast<Instruction*>(item.get()) || dynamic_cast<Module*>(item.get())
               || dynamic_cast<TextBlock*>(item.get()) || dynamic_cast<ValueIf*>(item.get())
               || dynamic_cast<ValueEndif*>(item.get()) || dynamic_cast<ValueElseIf*>(item.get()))
            {
                item->parent = this;
                itemList.push_back(item);
            }
            else
            {
                throw std::runtime_error("unknown item type for Macro.add: " + item->toString());
            }
            return item;
        }

        template <typename T, typename... Args>
        const std::shared_ptr<Item> addT(Args&&... args)
        {
            auto item = std::make_shared<T>(std::forward<Args>(args)...);
            return add(item);
        }

        void addComment0(const std::string& comment)
        {
            add(std::make_shared<TextBlock>("/* " + comment + " */\n"));
        }

        void setItems(const std::vector<std::shared_ptr<Item>>& items)
        {
            itemList = items;
        }

        const std::vector<std::shared_ptr<Item>>& items() const
        {
            return itemList;
        }

        std::string prettyPrint(const std::string& indent = "") const override
        {
            std::string ostream;
            ostream += indent + typeid(*this).name() + " \"" + name + "\"\n";
            for(const auto& i : itemList)
            {
                ostream += i->prettyPrint(indent + "|--");
            }
            return ostream;
        }

        std::string toString() const override
        {
            std::string s;
            if(0)
            {
                s += "// " + name + " { \n";
            }
            s += ".macro " + macro->toString();
            for(const auto& x : itemList)
            {
                // macro formatting
                std::string tmp = x->toString();
                size_t pos = tmp.find("\n");
                if(tmp.find("s_set_vgpr_msb") != std::string::npos)
                    tmp.insert(pos+1, "    ");
                s += "    " + tmp;
            }
            s += ".endm\n";
            if(0)
            {
                s += "// } " + name + "\n";
            }
            return s;
        }
    };

    struct StructuredModule : public Module
    {
        std::shared_ptr<Module> header;
        std::shared_ptr<Module> middle;
        std::shared_ptr<Module> footer;

        StructuredModule(const std::string& name = "")
            : Module(name)
        {
            header = std::make_shared<Module>("header");
            middle = std::make_shared<Module>("middle");
            footer = std::make_shared<Module>("footer");

            add(header);
            add(middle);
            add(footer);
        }

        StructuredModule(const StructuredModule& other)
            : Module(other)
            , header(other.header ? std::dynamic_pointer_cast<Module>(other.header->clone())
                                  : nullptr)
            , middle(other.middle ? std::dynamic_pointer_cast<Module>(other.middle->clone())
                                  : nullptr)
            , footer(other.footer ? std::dynamic_pointer_cast<Module>(other.footer->clone())
                                  : nullptr)
        {
        }
    };

    struct ValueSet : public Item
    {
        std::optional<std::string> ref;
        std::optional<int64_t>     value;
        int                        offset;
        int                        format;

        ValueSet(const std::string& name, int value, int offset = 0, int format = 0)
            : Item(name)
            , ref(std::nullopt)
            , value(value)
            , offset(offset)
            , format(format)
        {
        }

        ValueSet(const std::string& name, uint32_t value, int offset = 0, int format = 0)
            : Item(name)
            , ref(std::nullopt)
            , value(value)
            , offset(offset)
            , format(format)
        {
        }

        ValueSet(const std::string& name, const std::string& ref, int offset = 0, int format = 0)
            : Item(name)
            , ref(ref)
            , value(std::nullopt)
            , offset(offset)
            , format(format)
        {
        }

        std::string toString() const override
        {
            std::string t = ".set " + name + ", ";
            if(ref)
            {
                if(format == -1)
                {
                    t += ref.value();
                }
                else
                {
                    t += ref.value() + "+" + std::to_string(offset);
                }
            }
            else if(value)
            {
                if(format == -1)
                {
                    t += std::to_string(value.value());
                }
                else if(format == 0)
                {
                    t += std::to_string(value.value() + offset);
                }
                else if(format == 1)
                {
                    t += "0x" + toHex(value.value() + offset);
                }
            }
            t += "\n";
            return t;
        }

    private:
        std::string toHex(int num) const
        {
            std::stringstream ss;
            ss << std::hex << num;
            return ss.str();
        }
    };

    struct RegSet : public ValueSet
    {
        std::string regType;

        RegSet(const std::string& regType, const std::string& name, int value, int offset = 0)
            : ValueSet(name, value, offset)
            , regType(regType)
        {
            if(capOrDefault(getAsmCaps(), "HasVgprMSB") && regType == "v")
                setIdx(value, offset);
        }

        RegSet(const std::string& regType,
               const std::string& name,
               const std::string& value,
               int                offset = 0)
            : ValueSet(name, value, offset)
            , regType(regType)
        {
            if(capOrDefault(getAsmCaps(), "HasVgprMSB") && regType == "v")
                setIdx(value, offset);
        }

        inline void setIdx(int val, int offset) const
        {
            // std::cout << name.substr(4) << ": " << val + offset << "\n";
            rocIsa::getInstance().setVgprIdx(name.substr(4), val + offset);
        }

        inline void setIdx(const std::string& value, int offset) const
        {
            std::map<std::string, int> m = getVgprIdx();
            // std::cout << name.substr(4) << ": " << m[value.substr(4)] + offset << "\n";
            // use substr to skip prefix "vgpr"
            rocIsa::getInstance().setVgprIdx(name.substr(4), m[value.substr(4)] + offset);
        }

        std::string toString() const override
        {
            if(regType == "v" && capOrDefault(getAsmCaps(), "HasVgprMSB")){
                if(ref)
                {
                    setIdx(ref.value(), offset);
                }
                else if(value)
                {
                    setIdx(value.value(), offset);
                }
            }
            return ValueSet::toString();
        }
    };

    inline std::string field_desc(const std::string& field_name, int value, int bits = 0)
    {
        std::string bits_str = (bits > 0) ? " (" + std::to_string(bits) + "b)" : "";
        return field_name + bits_str + ": " + std::to_string(value);
    }

    struct BitfieldUnion
    {
        virtual std::string toString() const
        {
            return "0x" + toHex(value);
        }

        virtual int getValue() const
        {
            return value;
        }

        virtual std::string fields_desc() const = 0;
        virtual std::string desc() const        = 0;

    protected:
        int value;

        std::string toHex(int num) const
        {
            std::stringstream ss;
            ss << std::hex << num;
            return ss.str();
        }
    };

    union SrdUpperFields9XX
    {
        struct
        {
            uint32_t dst_sel_x : 3;
            uint32_t dst_sel_y : 3;
            uint32_t dst_sel_z : 3;
            uint32_t dst_sel_w : 3;
            uint32_t num_format : 3;
            uint32_t data_format : 4;
            uint32_t user_vm_enable : 1;
            uint32_t user_vm_mode : 1;
            uint32_t index_stride : 2;
            uint32_t add_tid_enable : 1;
            uint32_t _unusedA : 3;
            uint32_t nv : 1;
            uint32_t _unusedB : 2;
            uint32_t type : 2;
        };
        unsigned int value;

        SrdUpperFields9XX()
            : value(0)
        {
        }
    };

    struct SrdUpperValue9XX : public BitfieldUnion
    {
        SrdUpperFields9XX fields;

        static SrdUpperValue9XX staticInit()
        {
            SrdUpperValue9XX value;
            value.fields.data_format = 4;
            value.value              = value.fields.value;
            return value;
        }

        std::string fields_desc() const override
        {
            std::stringstream ss;
            ss << field_desc("dst_sel_x", fields.dst_sel_x, 3) << "\n"
               << field_desc("dst_sel_y", fields.dst_sel_y, 3) << "\n"
               << field_desc("dst_sel_z", fields.dst_sel_z, 3) << "\n"
               << field_desc("dst_sel_w", fields.dst_sel_w, 3) << "\n"
               << field_desc("num_format", fields.num_format, 3) << "\n"
               << field_desc("data_format", fields.data_format, 4) << "\n"
               << field_desc("user_vm_enable", fields.user_vm_enable, 1) << "\n"
               << field_desc("user_vm_mode", fields.user_vm_mode, 1) << "\n"
               << field_desc("index_stride", fields.index_stride, 2) << "\n"
               << field_desc("add_tid_enable", fields.add_tid_enable, 1) << "\n"
               << field_desc("_unusedA", fields._unusedA, 3) << "\n"
               << field_desc("nv", fields.nv, 1) << "\n"
               << field_desc("_unusedB", fields._unusedB, 2) << "\n"
               << field_desc("type", fields.type, 2);
            return ss.str();
        }

        std::string desc() const override
        {
            return "hex: " + toString() + "\n" + fields_desc();
        }
    };

    union SrdUpperFields10XX
    {
        struct
        {
            uint32_t dst_sel_x : 3;
            uint32_t dst_sel_y : 3;
            uint32_t dst_sel_z : 3;
            uint32_t dst_sel_w : 3;
            uint32_t format : 7;
            uint32_t _unusedA : 2;
            uint32_t index_stride : 2;
            uint32_t add_tid_enable : 1;
            uint32_t resource_level : 1;
            uint32_t _unusedB : 1;
            uint32_t LLC_noalloc : 2;
            uint32_t oob_select : 2;
            uint32_t type : 2;
        };
        unsigned int value;

        SrdUpperFields10XX()
            : value(0)
        {
        }
    };

    struct SrdUpperValue10XX : public BitfieldUnion
    {
        SrdUpperFields10XX fields;

        static SrdUpperValue10XX staticInit()
        {
            SrdUpperValue10XX value;
            value.fields.format         = 4;
            value.fields.resource_level = 1;
            value.fields.oob_select     = 3;
            value.value                 = value.fields.value;
            return value;
        }

        std::string fields_desc() const override
        {
            std::stringstream ss;
            ss << field_desc("dst_sel_x", fields.dst_sel_x, 3) << "\n"
               << field_desc("dst_sel_y", fields.dst_sel_y, 3) << "\n"
               << field_desc("dst_sel_z", fields.dst_sel_z, 3) << "\n"
               << field_desc("dst_sel_w", fields.dst_sel_w, 3) << "\n"
               << field_desc("format", fields.format, 7) << "\n"
               << field_desc("_unusedA", fields._unusedA, 2) << "\n"
               << field_desc("index_stride", fields.index_stride, 2) << "\n"
               << field_desc("add_tid_enable", fields.add_tid_enable, 1) << "\n"
               << field_desc("resource_level", fields.resource_level, 1) << "\n"
               << field_desc("_unusedB", fields._unusedB, 1) << "\n"
               << field_desc("LLC_noalloc", fields.LLC_noalloc, 2) << "\n"
               << field_desc("oob_select", fields.oob_select, 2) << "\n"
               << field_desc("type", fields.type, 2);
            return ss.str();
        }

        std::string desc() const override
        {
            return "hex: " + toString() + "\n" + fields_desc();
        }
    };

    union SrdUpperFields11XX
    {
        struct
        {
            uint32_t dst_sel_x : 3;
            uint32_t dst_sel_y : 3;
            uint32_t dst_sel_z : 3;
            uint32_t dst_sel_w : 3;
            uint32_t format : 7;
            uint32_t _unusedA : 2;
            uint32_t index_stride : 2;
            uint32_t add_tid_enable : 1;
            uint32_t resource_level : 1;
            uint32_t _unusedB : 1;
            uint32_t LLC_noalloc : 2;
            uint32_t oob_select : 2;
            uint32_t type : 2;
        };
        unsigned int value;

        SrdUpperFields11XX()
            : value(0)
        {
        }
    };

    struct SrdUpperValue11XX : public BitfieldUnion
    {
        SrdUpperFields11XX fields;

        static SrdUpperValue11XX staticInit()
        {
            SrdUpperValue11XX value;
            value.fields.format         = 4;
            value.fields.resource_level = 1;
            value.fields.oob_select     = 3;
            value.value                 = value.fields.value;
            return value;
        }

        std::string fields_desc() const override
        {
            std::stringstream ss;
            ss << field_desc("dst_sel_x", fields.dst_sel_x, 3) << "\n"
               << field_desc("dst_sel_y", fields.dst_sel_y, 3) << "\n"
               << field_desc("dst_sel_z", fields.dst_sel_z, 3) << "\n"
               << field_desc("dst_sel_w", fields.dst_sel_w, 3) << "\n"
               << field_desc("format", fields.format, 7) << "\n"
               << field_desc("_unusedA", fields._unusedA, 2) << "\n"
               << field_desc("index_stride", fields.index_stride, 2) << "\n"
               << field_desc("add_tid_enable", fields.add_tid_enable, 1) << "\n"
               << field_desc("resource_level", fields.resource_level, 1) << "\n"
               << field_desc("_unusedB", fields._unusedB, 1) << "\n"
               << field_desc("LLC_noalloc", fields.LLC_noalloc, 2) << "\n"
               << field_desc("oob_select", fields.oob_select, 2) << "\n"
               << field_desc("type", fields.type, 2);
            return ss.str();
        }

        std::string desc() const override
        {
            return "hex: " + toString() + "\n" + fields_desc();
        }
    };

    union SrdUpperFields12XX
    {
        struct
        {
            uint32_t dst_sel_x : 3;
            uint32_t dst_sel_y : 3;
            uint32_t dst_sel_z : 3;
            uint32_t dst_sel_w : 3;
            uint32_t format : 7;
            uint32_t _unusedA : 2;
            uint32_t index_stride : 2;
            uint32_t add_tid_enable : 1;
            uint32_t resource_level : 1;
            uint32_t _unusedB : 3;
            uint32_t oob_select : 2;
            uint32_t type : 2;
        };
        unsigned int value;

        SrdUpperFields12XX()
            : value(0)
        {
        }
    };

    union SrdUpperFields125X
    {
        struct
        {
            uint32_t num_records_upper : 6;
            uint32_t reserved : 6;
            uint32_t stride : 14;
            uint32_t stride_scale : 2;
            uint32_t swizzle_enable : 1;
            uint32_t oob_select : 1;
            uint32_t type : 2;
        };
        unsigned int value;

        SrdUpperFields125X()
            : value(0)
        {
        }
    };

    struct SrdUpperValue12XX : public BitfieldUnion
    {
        SrdUpperFields12XX fields;

        static SrdUpperValue12XX staticInit()
        {
            SrdUpperValue12XX value;
            value.fields.format     = 32;
            value.fields.oob_select = 3;
            value.value             = value.fields.value;
            return value;
        }

        std::string fields_desc() const override
        {
            std::stringstream ss;
            ss << field_desc("dst_sel_x", fields.dst_sel_x, 3) << "\n"
               << field_desc("dst_sel_y", fields.dst_sel_y, 3) << "\n"
               << field_desc("dst_sel_z", fields.dst_sel_z, 3) << "\n"
               << field_desc("dst_sel_w", fields.dst_sel_w, 3) << "\n"
               << field_desc("format", fields.format, 7) << "\n"
               << field_desc("_unusedA", fields._unusedA, 2) << "\n"
               << field_desc("index_stride", fields.index_stride, 2) << "\n"
               << field_desc("add_tid_enable", fields.add_tid_enable, 1) << "\n"
               << field_desc("resource_level", fields.resource_level, 1) << "\n"
               << field_desc("_unusedB", fields._unusedB, 3) << "\n"
               << field_desc("oob_select", fields.oob_select, 2) << "\n"
               << field_desc("type", fields.type, 2);
            return ss.str();
        }

        std::string desc() const override
        {
            return "hex: " + toString() + "\n" + fields_desc();
        }
    };

    struct SrdUpperValue125X : public BitfieldUnion
    {
        SrdUpperFields125X fields;

        static SrdUpperValue125X staticInit()
        {
            SrdUpperValue125X value;
            value.value = value.fields.value;
            return value;
        }

        std::string fields_desc() const override
        {
            std::stringstream ss;
            ss << field_desc("num_records_upper", fields.num_records_upper, 6) << "\n"
               << field_desc("reserved", fields.reserved, 6) << "\n"
               << field_desc("stride", fields.stride, 14) << "\n"
               << field_desc("stride_scale", fields.stride_scale, 2) << "\n"
               << field_desc("swizzle_enable", fields.swizzle_enable, 1) << "\n"
               << field_desc("oob_select", fields.oob_select, 1) << "\n"
               << field_desc("type", fields.type, 2);
            return ss.str();
        }

        std::string desc() const override
        {
            return "hex: " + toString() + "\n" + fields_desc();
        }

    };

    std::shared_ptr<BitfieldUnion> SrdUpperValue(const IsaVersion& isa);

    /***************************************
     * Signatures
    ***************************************/

    struct SignatureArgument : public Item
    {
        static const std::unordered_map<std::string, int> ValueTypeSizeDict;

        SignatureValueKind valueKind;
        std::string        valueType;
        int                offset;
        int                size;
        std::string        addrSpaceQual;

        SignatureArgument(const int          offset,
                          const std::string& name,
                          SignatureValueKind valueKind,
                          const std::string& valueType,
                          const std::string& addrSpaceQual = "")
            : Item(name)
            , valueKind(valueKind)
            , valueType(valueType)
            , offset(offset)
            , size(valueToSize(valueKind, valueType))
            , addrSpaceQual(addrSpaceQual)
        {
        }

        int valueToSize(SignatureValueKind valueKind, const std::string& valueType) const
        {
            if(valueKind == SignatureValueKind::SIG_GLOBALBUFFER)
            {
                return 8;
            }

            auto it = ValueTypeSizeDict.find(valueType);
            if(it != ValueTypeSizeDict.end())
            {
                return it->second;
            }

            throw std::runtime_error("Unknown value type: " + valueType);
        }

        std::string valueKindToStr() const
        {
            if(valueKind == SignatureValueKind::SIG_GLOBALBUFFER)
            {
                return "global_buffer";
            }
            else if(valueKind == SignatureValueKind::SIG_VALUE)
            {
                return "by_value";
            }

            throw std::runtime_error("Unknown value kind");
        }

        std::string toString() const override
        {
            std::string signatureIndent = "        ";
            std::string kStr;
            kStr += signatureIndent.substr(2) + "- .name:            " + name + "\n";
            kStr += signatureIndent + ".size:            " + std::to_string(size) + "\n";
            kStr += signatureIndent + ".offset:          " + std::to_string(offset) + "\n";
            kStr += signatureIndent + ".value_kind:      " + valueKindToStr() + "\n";
            kStr += signatureIndent + ".value_type:      " + valueType + "\n";
            if(!addrSpaceQual.empty())
            {
                kStr += signatureIndent + ".address_space:   " + addrSpaceQual + "\n";
            }
            return kStr;
        }
    };

    struct SignatureKernelDescriptor : public Item
    {
        int                totalVgprs;
        int                totalAgprs;
        int                totalSgprs;
        int                originalTotalVgprs;
        int                accumOffset;
        int                groupSegSize;
        std::array<int, 3> sgprWorkGroup;
        int                vgprWorkItem;
        int                numSgprPreload;

        SignatureKernelDescriptor(const std::string&        name,
                                  int                       groupSegSize,
                                  const std::array<int, 3>& sgprWorkGroup,
                                  int                       vgprWorkItem,
                                  int                       totalVgprs      = 0,
                                  int                       totalAgprs      = 0,
                                  int                       totalSgprs      = 0,
                                  int                       numSgprPreload  = 0)
            : Item(name)
            , groupSegSize(groupSegSize)
            , sgprWorkGroup(sgprWorkGroup)
            , vgprWorkItem(vgprWorkItem)
            , totalVgprs(totalVgprs)
            , totalAgprs(totalAgprs)
            , totalSgprs(totalSgprs)
            , originalTotalVgprs(totalVgprs)
            , numSgprPreload(numSgprPreload)
        {
            if(capOrDefault(getArchCaps(), "ArchAccUnifiedRegs"))
            {
                accumOffset      = std::ceil(totalVgprs / 8.0) * 8;
                this->totalVgprs = accumOffset + totalAgprs;
            }
            else
            {
                accumOffset      = -1;
                this->totalVgprs = totalVgprs;
            }
        }

        void setGprs(int totalVgprs, int totalAgprs, int totalSgprs)
        {
            if(capOrDefault(getArchCaps(), "ArchAccUnifiedRegs"))
            {
                accumOffset      = std::ceil(totalVgprs / 8.0) * 8;
                this->totalVgprs = accumOffset + totalAgprs;
            }
            else
            {
                accumOffset      = -1;
                this->totalVgprs = std::max(totalAgprs, totalVgprs);
            }
            originalTotalVgprs = totalVgprs;
            this->totalAgprs   = totalAgprs;
            this->totalSgprs   = totalSgprs;
        }

        int getNextFreeVgpr() const
        {
            return totalVgprs;
        }

        int getNextFreeSgpr() const
        {
            return totalSgprs;
        }

        std::string toString() const override
        {
            std::string kdIndent = "  ";
            std::string kStr;
            kStr += ".amdgcn_target \"amdgcn-amd-amdhsa--" + isaToGfx(kernel().isaVersion) + "\"\n";
            kStr += ".text\n";
            kStr += ".protected " + name + "\n";
            kStr += ".globl " + name + "\n";
            kStr += ".p2align 8\n";
            kStr += ".type " + name + ",@function\n";
            kStr += ".section .rodata,#alloc\n";
            kStr += ".p2align 6\n";
            kStr += ".amdhsa_kernel " + name + "\n";
            kStr += kdIndent + ".amdhsa_user_sgpr_kernarg_segment_ptr 1\n";
            if(accumOffset != -1)
            {
                kStr += kdIndent + ".amdhsa_accum_offset " + std::to_string(accumOffset)
                        + " // accvgpr offset\n";
            }
            kStr += kdIndent + ".amdhsa_next_free_vgpr " + std::to_string(totalVgprs)
                    + " // vgprs\n";
            kStr += kdIndent + ".amdhsa_next_free_sgpr " + std::to_string(totalSgprs)
                    + " // sgprs\n";
            kStr += kdIndent + ".amdhsa_group_segment_fixed_size " + std::to_string(groupSegSize)
                    + " // lds bytes\n";
            if(capOrDefault(getArchCaps(), "HasWavefrontSize32Directive"))
            {
                if(kernel().wavefront == 32)
                {
                    kStr += kdIndent + ".amdhsa_wavefront_size32 1 // 32-thread wavefronts\n";
                }
                else
                {
                    kStr += kdIndent + ".amdhsa_wavefront_size32 0 // 64-thread wavefronts\n";
                }
            }
            kStr += kdIndent + ".amdhsa_private_segment_fixed_size 0\n";
            kStr += kdIndent + ".amdhsa_system_sgpr_workgroup_id_x "
                    + std::to_string(sgprWorkGroup[0]) + "\n";
            kStr += kdIndent + ".amdhsa_system_sgpr_workgroup_id_y "
                    + std::to_string(sgprWorkGroup[1]) + "\n";
            kStr += kdIndent + ".amdhsa_system_sgpr_workgroup_id_z "
                    + std::to_string(sgprWorkGroup[2]) + "\n";
            kStr += kdIndent + ".amdhsa_system_vgpr_workitem_id " + std::to_string(vgprWorkItem)
                    + "\n";
            kStr += kdIndent + ".amdhsa_float_denorm_mode_32 3\n";
            kStr += kdIndent + ".amdhsa_float_denorm_mode_16_64 3\n";
            if(numSgprPreload)
            {
                // kernArg ptr(2 sgprs) is preloaded in user sgpr, but not counted in preload_length
                kStr += kdIndent + ".amdhsa_user_sgpr_count "
                        + std::to_string(numSgprPreload + 2) + "\n";
                kStr += kdIndent + ".amdhsa_user_sgpr_kernarg_preload_length "
                        + std::to_string(numSgprPreload) + "\n";
                kStr += kdIndent + ".amdhsa_user_sgpr_kernarg_preload_offset 0\n";
            }
            kStr += ".end_amdhsa_kernel\n";
            kStr += ".text\n";
            kStr += block("Num VGPR   =" + std::to_string(originalTotalVgprs));
            kStr += block("Num AccVGPR=" + std::to_string(totalAgprs));
            kStr += block("Num SGPR   =" + std::to_string(totalSgprs));
            return kStr;
        }

        std::string prettyPrint(const std::string& indent = "") const override
        {
            std::string ostream;
            ostream += indent + demangle(typeid(*this).name()) + " ";
            return ostream;
        }
    };

    struct SignatureCodeMeta : public Item
    {
        int                            kernArgsVersion;
        int                            groupSegSize;
        int                            flatWgSize;
        std::string                    codeObjectVersion;
        int                            totalVgprs;
        int                            totalSgprs;
        int                            offset;
        std::vector<SignatureArgument> argList;

        SignatureCodeMeta(const std::string& name,
                          int                kernArgsVersion,
                          int                groupSegSize,
                          int                flatWgSize,
                          const std::string& codeObjectVersion,
                          int                totalVgprs = 0,
                          int                totalSgprs = 0)
            : Item(name)
            , kernArgsVersion(kernArgsVersion)
            , groupSegSize(groupSegSize)
            , flatWgSize(flatWgSize)
            , codeObjectVersion(codeObjectVersion)
            , totalVgprs(totalVgprs)
            , totalSgprs(totalSgprs)
            , offset(0)
        {
        }

        void setGprs(int totalVgprs, int totalSgprs)
        {
            this->totalVgprs = totalVgprs;
            this->totalSgprs = totalSgprs;
        }

        std::string toString() const override
        {
            std::string kStr;
            kStr += ".amdgpu_metadata\n";
            kStr += "---\n";
            kStr += "custom.config:\n";
            kStr += "  InternalSupportParams:\n";
            kStr += "    KernArgsVersion: " + std::to_string(kernArgsVersion) + "\n";
            kStr += "amdhsa.version:\n";
            kStr += "  - 1\n";
            // COv5 and COv6 share metadata version 1.2; the runtime reads the
            // code object version from here, not from the ELF header.
            if(codeObjectVersion == "4" || codeObjectVersion == "default")
            {
                kStr += "  - 1\n";
            }
            else if(codeObjectVersion == "5" || codeObjectVersion == "6")
            {
                kStr += "  - 2\n";
            }
            else
            {
                throw std::runtime_error("Unknown code object version: " + codeObjectVersion);
            }
            kStr += "amdhsa.kernels:\n";
            kStr += "  - .name: " + name + "\n";
            kStr += "    .symbol: '" + name + ".kd'\n";
            kStr += "    .language:                   OpenCL C\n";
            kStr += "    .language_version:\n";
            kStr += "      - 2\n";
            kStr += "      - 0\n";
            kStr += "    .args:\n";
            for(const auto& arg : argList)
            {
                kStr += arg.toString();
            }
            kStr += "    .group_segment_fixed_size:   " + std::to_string(groupSegSize) + "\n";
            kStr += "    .kernarg_segment_align:      8\n";
            kStr += "    .kernarg_segment_size:       " + std::to_string(((offset + 7) / 8) * 8)
                    + "\n";
            kStr += "    .max_flat_workgroup_size:    " + std::to_string(flatWgSize) + "\n";
            kStr += "    .private_segment_fixed_size: 0\n";
            kStr += "    .sgpr_count:                 " + std::to_string(totalSgprs) + "\n";
            kStr += "    .sgpr_spill_count:           0\n";
            kStr += "    .vgpr_count:                 " + std::to_string(totalVgprs) + "\n";
            kStr += "    .vgpr_spill_count:           0\n";
            kStr += "    .wavefront_size:             " + std::to_string(kernel().wavefront) + "\n";
            kStr += "...\n";
            kStr += ".end_amdgpu_metadata\n";
            kStr += name + ":\n";
            return kStr;
        }

        void addArg(const std::string&                name,
                    SignatureValueKind                kind,
                    const std::string&                type,
                    const std::optional<std::string>& addrSpaceQual = std::nullopt)
        {
            SignatureArgument sa(offset, name, kind, type, addrSpaceQual.value_or(""));
            argList.push_back(sa);
            offset += sa.size;
        }

        std::string prettyPrint(const std::string& indent = "") const override
        {
            std::string ostream;
            ostream += indent + demangle(typeid(*this).name()) + " ";
            return ostream;
        }
    };

    struct SignatureBase : public Item
    {
        SignatureKernelDescriptor kernelDescriptor;
        SignatureCodeMeta         codeMeta;

        SignatureBase(const std::string&        kernelName,
                      int                       kernArgsVersion,
                      const std::string&        codeObjectVersion,
                      int                       groupSegmentSize,
                      const std::array<int, 3>& sgprWorkGroup,
                      int                       vgprWorkItem,
                      int                       flatWorkGroupSize,
                      int                       totalVgprs      = 0,
                      int                       totalAgprs      = 0,
                      int                       totalSgprs      = 0,
                      int                       numSgprPreload  = 0)
            : Item(kernelName)
            , kernelDescriptor(kernelName,
                               groupSegmentSize,
                               sgprWorkGroup,
                               vgprWorkItem,
                               totalVgprs,
                               totalAgprs,
                               totalSgprs,
                               numSgprPreload)
            , codeMeta(kernelName,
                       kernArgsVersion,
                       groupSegmentSize,
                       flatWorkGroupSize,
                       codeObjectVersion,
                       totalVgprs,
                       totalSgprs)
            , descriptionTopic(TextBlock(""))
        {
        }

        void setGprs(int totalVgprs, int totalAgprs, int totalSgprs)
        {
            kernelDescriptor.setGprs(totalVgprs, totalAgprs, totalSgprs);
            codeMeta.setGprs(totalVgprs, totalSgprs);
        }

        void addArg(const std::string&                name,
                    SignatureValueKind                kind,
                    const std::string&                type,
                    const std::optional<std::string>& addrSpaceQual = std::nullopt)
        {
            codeMeta.addArg(name, kind, type, addrSpaceQual);
        }

        void addDescriptionTopic(const std::string& text)
        {
            descriptionTopic = std::move(TextBlock(block3Line(text)));
        }

        void addDescriptionBlock(const std::string& text)
        {
            descriptionList.emplace_back(TextBlock(block(text)));
        }

        void addDescription(const std::string& text)
        {
            descriptionList.emplace_back(TextBlock(slash(text)));
        }

        int getNextFreeVgpr() const
        {
            return kernelDescriptor.getNextFreeVgpr();
        }

        int getNextFreeSgpr() const
        {
            return kernelDescriptor.getNextFreeSgpr();
        }

        void clearDescription()
        {
            descriptionList.clear();
        }

        std::string toString() const override
        {
            std::string kStr;
            kStr += kernelDescriptor.toString();
            auto topic = descriptionTopic.toString();
            if(!topic.empty())
            {
                kStr += topic;
            }
            for(const auto& i : descriptionList)
            {
                kStr += i.toString();
            }
            kStr += codeMeta.toString();
            return kStr;
        }

        std::string prettyPrint(const std::string& indent = "") const override
        {
            std::string ostream;
            ostream += indent + demangle(typeid(*this).name()) + " ";
            return ostream;
        }

    private:
        TextBlock              descriptionTopic;
        std::vector<TextBlock> descriptionList;
    };

    struct KernelBody : public Item
    {
        std::shared_ptr<SignatureBase> signature;
        std::shared_ptr<Module>        body;
        int                            totalVgprs;
        int                            totalAgprs;
        int                            totalSgprs;

        KernelBody(const std::string& name)
            : Item(name)
        {
        }

        void addSignature(const std::shared_ptr<SignatureBase>& signature)
        {
            this->signature = signature;
        }

        void addBody(const std::shared_ptr<Module>& body)
        {
            this->body = body;
        }

        void setGprs(int totalVgprs, int totalAgprs, int totalSgprs)
        {
            this->totalVgprs = totalVgprs;
            this->totalAgprs = totalAgprs;
            this->totalSgprs = totalSgprs;
            if(signature)
            {
                signature->setGprs(totalVgprs, totalAgprs, totalSgprs);
            }
        }

        int getNextFreeVgpr() const
        {
            return signature ? signature->getNextFreeVgpr() : 0;
        }

        int getNextFreeSgpr() const
        {
            return signature ? signature->getNextFreeSgpr() : 0;
        }

        std::string toString() const override
        {
            std::string kStr = TextBlock(block3Line("Begin Kernel")).toString();
            if(signature)
            {
                kStr += signature->toString();
            }
            if(body)
            {
                kStr += body->toString();
            }
            else
            {
                throw std::runtime_error("Kernel body is empty");
            }
            return kStr;
        }
    };
} // namespace rocisa
