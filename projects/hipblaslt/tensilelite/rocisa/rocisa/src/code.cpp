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

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace rocisa
{
    std::vector<std::shared_ptr<Item>>
        cloneItemList(const std::vector<std::shared_ptr<Item>>& itemList)
    {
        std::vector<std::shared_ptr<Item>> clonedItemList;
        for(const auto& item : itemList)
        {
            std::shared_ptr<Item> cloned;
            if(typeid(item.get()) == typeid(Module))
            {
                cloned = std::make_shared<Module>(*dynamic_cast<Module*>(item.get()));
            }
            else
                cloned = item->clone();
            clonedItemList.push_back(cloned);
        }
        return std::move(clonedItemList);
    }

    std::shared_ptr<BitfieldUnion> SrdUpperValue(const IsaVersion& isa)
    {
        if(isa[0] == 12)
        {
            if(isa[1] == 5)
                return std::make_shared<SrdUpperValue125X>(SrdUpperValue125X::staticInit());
            else
                return std::make_shared<SrdUpperValue12XX>(SrdUpperValue12XX::staticInit());
        }
        else if(isa[0] == 11)
        {
            return std::make_shared<SrdUpperValue11XX>(SrdUpperValue11XX::staticInit());
        }
        else if(isa[0] == 10)
        {
            return std::make_shared<SrdUpperValue10XX>(SrdUpperValue10XX::staticInit());
        }
        else
        {
            return std::make_shared<SrdUpperValue9XX>(SrdUpperValue9XX::staticInit());
        }
    }

    auto SrdUpperValueTuple(const nb::tuple& t)
    {
        return rocisa::SrdUpperValue(
            IsaVersion{nb::cast<int>(t[0]), nb::cast<int>(t[1]), nb::cast<int>(t[2])});
    }

    const std::unordered_map<std::string, int> SignatureArgument::ValueTypeSizeDict
        = {{"i8", 1},
           {"i16", 2},
           {"i32", 4},
           {"i64", 8},
           {"u8", 1},
           {"u16", 2},
           {"u32", 4},
           {"u64", 8},
           {"bf16", 2},
           {"f16", 2},
           {"f32", 4},
           {"f32c", 8},
           {"f16c", 4},
           {"bf16c", 4},
           {"f64", 8},
           {"f64c", 16},
           {"pkf16", 4},
           {"struct", 8}};
} // namespace rocisa

void init_code(nb::module_ m)
{
    auto m_code = m.def_submodule("code", "rocIsa code submodule.");

    nb::class_<rocisa::Label, rocisa::Item>(m_code, "Label")
        .def(nb::init<int, const std::string&, int>(),
             nb::arg("label"),
             nb::arg("comment"),
             nb::arg("alignment") = 1)
        .def(nb::init<const std::string&, const std::string&, int>(),
             nb::arg("label"),
             nb::arg("comment"),
             nb::arg("alignment") = 1)
        .def_static("getFormatting", &rocisa::Label::getFormatting)
        .def_rw("label", &rocisa::Label::label)
        .def_rw("comment", &rocisa::Label::comment)
        .def_rw("alignment", &rocisa::Label::alignment)
        .def("getLabelName", &rocisa::Label::getLabelName)
        .def("__str__", &rocisa::Label::toString)
        .def("__deepcopy__",
             [](const rocisa::Label& self, nb::dict&) {
                 rocisa::Label* new_label = new rocisa::Label(self);
                 return new_label;
             })
        .def("__getstate__",
             [](const rocisa::Label& self) {
                 return std::make_tuple(self.name, self.label, self.comment, self.alignment);
             })
        .def("__setstate__",
             [](rocisa::Label&                                                            self,
                std::tuple<std::string, std::variant<std::string, int>, std::string, int> state) {
                 new(&self)
                     rocisa::Label(std::get<1>(state), std::get<2>(state), std::get<3>(state));
                 self.name = std::get<0>(state);
             });

    nb::class_<rocisa::TextBlock, rocisa::Item>(m_code, "TextBlock")
        .def(nb::init<const std::string&>(), nb::arg("text"))
        .def("__str__", &rocisa::TextBlock::toString)
        .def("__deepcopy__",
             [](const rocisa::TextBlock& self, nb::dict&) {
                 rocisa::TextBlock* new_text_block = new rocisa::TextBlock(self.text);
                 new_text_block->name              = self.name;
                 return new_text_block;
             })
        .def("__getstate__",
             [](const rocisa::TextBlock& self) { return std::make_tuple(self.name, self.text); })
        .def("__setstate__",
             [](rocisa::TextBlock& self, const std::tuple<std::string, std::string>& state) {
                 new(&self) rocisa::TextBlock(std::get<1>(state));
                 self.name = std::get<0>(state);
             });

    // Scheduler-introspection seam category (logical-IR migration). Exposed so
    // the Python scheduler's sched_is_* predicates can classify a LogicalLeaf.
    nb::enum_<rocisa::SchedCategory>(m_code, "SchedCategory")
        .value("NONE", rocisa::SchedCategory::None)
        .value("Other", rocisa::SchedCategory::Other)
        .value("GlobalRead", rocisa::SchedCategory::GlobalRead)
        .value("SMemLoad", rocisa::SchedCategory::SMemLoad)
        .value("LocalRead", rocisa::SchedCategory::LocalRead)
        .value("LocalWrite", rocisa::SchedCategory::LocalWrite)
        .value("MFMA", rocisa::SchedCategory::MFMA);

    // Carrier leaf for StinkyTofu logical-IR instructions inside a rocisa Module
    // tree. Instances are built on the C++ side (the conversion glue); Python only
    // needs the type registered so isinstance/downcast work once leaves appear in
    // a tree. No constructor is exposed here on purpose. schedCategory() /
    // schedOpcodeName() let the scheduler classify the leaf (see ir.py).
    nb::class_<rocisa::LogicalLeaf, rocisa::Item>(m_code, "LogicalLeaf")
        .def("__str__", &rocisa::LogicalLeaf::toString)
        // Lifecycle (logical-IR migration, Phase 2 §7.5): the scheduler deep-copies
        // items it moves between iteration buckets (deepcopy(item) / deepcopy(src)),
        // and a deepcopy'd Module clones each child item via clone(). Route both to
        // LogicalLeaf::clone(), which deep-copies the wrapped LogicalInstruction
        // (rebuilt from rocisaInst). Sharing the logicalInst by shared_ptr is NOT
        // safe: it is an intrusive-list node that can occupy only one list position,
        // so two copies that share it make the lowering drop the instruction from
        // the earlier copy (see LogicalLeaf::clone() / cloneLeafDeep).
        .def("__deepcopy__",
             [](const rocisa::LogicalLeaf& self, nb::dict&) { return self.clone(); })
        .def("schedCategory", &rocisa::LogicalLeaf::schedCategory)
        .def("schedOpcodeName", &rocisa::LogicalLeaf::schedOpcodeName)
        // Transitional rocisa view (logical-IR migration): the original rocisa
        // instruction this leaf replaced (or None). Exposed so the Python
        // scheduler's in-path rocisa passes that still read an instruction's raw
        // shape -- type(x).__name__ / .dst / .srcs / str(x) / isinstance(x, SomeRocisaClass)
        // -- can unwrap a leaf to the exact instruction it stands in for and stay
        // byte-identical to the pre-flip rocisa tree (ir.sched_rocisa_view). Mirrors
        // how the C++ insertDelayAlu pass already consumes rocisaInst. Removed once
        // those passes move onto the logical IR and the rocisa classes retire.
        .def_prop_ro("rocisaInst",
                     [](const rocisa::LogicalLeaf& self) { return self.rocisaInst; })
        // Scheduler source-register seam (logical-IR migration, §2.3). A matrix
        // leaf (MFMA/SMFMA/MXMFMA) carries no rocisaInst, so the scheduler cannot
        // reach its source operands through sched_rocisa_view. This exposes the
        // operands the pre-flip rocisa exposed via .a/.b(/.metadata|/.mxsa/.mxsb)
        // as a list of RegisterContainer, so hasDependency (via ir.sched_src_regs)
        // tests read/write overlap byte-identically without a rocisa bridge. Empty
        // for non-matrix leaves (their operands come from rocisaInst instead).
        .def_prop_ro("schedSrcRegs",
                     [](const rocisa::LogicalLeaf& self) { return self.schedSrcRegs; })
        // LDS mem-token forwarding (Phase 3 §10.2 A): same signature as rocisa
        // Instruction so a leaf is a drop-in for inst.setMemToken(...).
        .def("setMemToken", &rocisa::LogicalLeaf::setMemToken, nb::arg("token").none())
        .def("getMemToken", &rocisa::LogicalLeaf::getMemToken)
        // GIR frame-action forwarding (logical-IR migration): same signature as
        // rocisa Instruction so a leaf is a drop-in for the
        // gir_to_rocisa._stamp_action item.setGirActionData(...) call. Parses the
        // same accesses dicts as the Instruction binding, then forwards onto the
        // leaf's wrapped logical instruction's giraction.
        .def(
            "setGirActionData",
            [](rocisa::LogicalLeaf& self,
               uint64_t             actionId,
               uint64_t             anchorAction,
               rocisa::GirActionKind kind,
               const nb::sequence&   accesses) {
                std::vector<rocisa::GirAccess> out;
                for(auto item : accesses)
                {
                    auto              d = nb::cast<nb::dict>(item);
                    rocisa::GirAccess a;
                    a.isWrite    = nb::cast<bool>(d["is_write"]);
                    a.operand    = nb::cast<int>(d["operand"]);
                    a.ring       = nb::cast<int>(d["ring"]);
                    a.genId      = nb::cast<int>(d["gen"]);
                    a.gdelta     = nb::cast<int>(d["gdelta"]);
                    a.absolute   = nb::cast<int>(d["absolute"]);
                    a.crossAgent = nb::cast<bool>(d["cross_agent"]);
                    out.push_back(std::move(a));
                }
                self.setGirActionData(actionId, anchorAction, kind, out);
            },
            nb::arg("action_id"),
            nb::arg("anchor_action"),
            nb::arg("kind"),
            nb::arg("accesses"))
        .def("clearGirActionData", &rocisa::LogicalLeaf::clearGirActionData)
        .def("getGirActionData",
             [](const rocisa::LogicalLeaf& self) -> nb::object {
                 auto data = self.getGirActionData();
                 if(!data)
                     return nb::none();
                 nb::dict result;
                 result["action_id"]     = nb::int_(data->actionId);
                 result["anchor_action"] = nb::int_(data->anchorAction);
                 result["kind"]          = nb::int_(static_cast<uint8_t>(data->kind));
                 nb::list accesses;
                 for(const rocisa::GirAccess& src : data->accesses)
                 {
                     nb::dict access;
                     access["is_write"]    = nb::bool_(src.isWrite);
                     access["operand"]     = nb::int_(src.operand);
                     access["ring"]        = nb::int_(src.ring);
                     access["gen"]         = nb::int_(src.genId);
                     access["gdelta"]      = nb::int_(src.gdelta);
                     access["absolute"]    = nb::int_(src.absolute);
                     access["cross_agent"] = nb::bool_(src.crossAgent);
                     accesses.append(std::move(access));
                 }
                 result["accesses"] = accesses;
                 return result;
             })
        // Mutable waitcnt properties (logical-IR migration, §7.5 -- first mutable
        // leaf). The scheduler rewrites waitCode.dscnt and appends to
        // waitCode.comment after the leaf is built, so expose them as read/write
        // properties forwarding to the wrapped logical instruction (and mirrored
        // onto rocisaInst). A waitcnt leaf is then a drop-in for the rocisa
        // SWaitCnt at KernelWriter._makeSubIterSchedule's .dscnt / .comment sites.
        .def_prop_rw("dscnt",
                     &rocisa::LogicalLeaf::getWaitDscnt,
                     &rocisa::LogicalLeaf::setWaitDscnt)
        .def_prop_rw("comment",
                     &rocisa::LogicalLeaf::getLeafComment,
                     &rocisa::LogicalLeaf::setLeafComment);

    nb::class_<rocisa::Module, rocisa::Item>(m_code, "Module")
        .def(nb::init<const std::string&>(), nb::arg("name") = "")
        .def_rw("isCallable", &rocisa::Module::isCallable)
        .def_rw("callableName", &rocisa::Module::callableName)
        .def("setParent", &rocisa::Module::setParent)
        .def("setNoOpt", &rocisa::Module::setNoOpt)
        .def("isNoOpt", &rocisa::Module::isNoOpt)
        .def("findNamedItem", &rocisa::Module::findNamedItem)
        .def("setInlineAsmPrintMode", &rocisa::Module::setInlineAsmPrintMode)
        .def("addSpaceLine", &rocisa::Module::addSpaceLine)
        .def("add", &rocisa::Module::add, nb::arg("item"), nb::arg("pos") = -1)
        // nanobind cannot reliably bind the same method signatures that differ
        // only by const-ness, so indirectly bind via a lambda. This manifests
        // as a mangled name clash on Windows.
        .def("addItems",
             [](rocisa::Module& self, const std::vector<std::shared_ptr<rocisa::Item>>& items) {
                 self.addItems(items);
             })
        .def("appendModule", &rocisa::Module::appendModule)
        .def("addModuleAsFlatItems", &rocisa::Module::addModuleAsFlatItems)
        .def("findIndex", &rocisa::Module::findIndex)
        .def("findIndexByType", &rocisa::Module::findIndexByType)
        .def("addComment", &rocisa::Module::addComment)
        .def("addCommentAlign", &rocisa::Module::addCommentAlign)
        .def("addComment0", &rocisa::Module::addComment0)
        .def("addComment1", &rocisa::Module::addComment1)
        .def("addComment2", &rocisa::Module::addComment2)
        .def("prettyPrint", &rocisa::Module::prettyPrint)
        .def("count", &rocisa::Module::count)
        .def("getItem", &rocisa::Module::getItem)
        .def("setItem", &rocisa::Module::setItem)
        // nanobind cannot reliably bind the same method signatures that differ
        // only by const-ness, so indirectly bind via a lambda. This manifests
        // as a mangled name clash on Windows.
        .def("setItems",
             [](rocisa::Module& self, const std::vector<std::shared_ptr<rocisa::Item>>& items) {
                 self.setItems(items);
             })
        .def("items", &rocisa::Module::items)
        .def("itemsSize", &rocisa::Module::itemsSize)
        .def("replaceItem", &rocisa::Module::replaceItem)
        .def("replaceItemByIndex", &rocisa::Module::replaceItemByIndex)
        .def("removeItemByIndex", &rocisa::Module::removeItemByIndex)
        .def("removeItem", &rocisa::Module::removeItem)
        .def("removeItemsByName", &rocisa::Module::removeItemsByName)
        .def("popFirstItem", &rocisa::Module::popFirstItem)
        .def("popFirstNItems", &rocisa::Module::popFirstNItems)
        .def("flatitems", &rocisa::Module::flatitems)
        .def("addTempVgpr", &rocisa::Module::addTempVgpr)
        .def("__str__", &rocisa::Module::toString)
        .def("__deepcopy__",
             [](const rocisa::Module& self, nb::dict&) {
                 rocisa::Module* new_module = new rocisa::Module(self);
                 return new_module;
             })
        .def("__reduce__", [](const rocisa::Module& self) {
            throw std::runtime_error("Module is not picklable");
        });

    nb::class_<rocisa::Macro, rocisa::Item>(m_code, "Macro")
        .def(nb::init<const std::string&, const std::vector<InstructionInput>&>(),
             nb::arg("name"),
             nb::arg("args"))
        .def("add", &rocisa::Macro::add)
        .def("addComment0", &rocisa::Macro::addComment0)
        .def("setItems", &rocisa::Macro::setItems)
        .def("items", &rocisa::Macro::items)
        .def("prettyPrint", &rocisa::Macro::prettyPrint)
        .def("__str__", &rocisa::Macro::toString)
        .def("__deepcopy__",
             [](const rocisa::Macro& self, nb::dict&) {
                 rocisa::Macro* new_macro = new rocisa::Macro(self);
                 return new_macro;
             })
        .def("__reduce__", [](const rocisa::Module& self) {
            throw std::runtime_error("Macro is not picklable");
        });

    nb::class_<rocisa::StructuredModule, rocisa::Module>(m_code, "StructuredModule")
        .def(nb::init<const std::string&>(), nb::arg("name") = "")
        .def_rw("header", &rocisa::StructuredModule::header)
        .def_rw("middle", &rocisa::StructuredModule::middle)
        .def_rw("footer", &rocisa::StructuredModule::footer)
        .def("__deepcopy__",
             [](const rocisa::StructuredModule& self, nb::dict&) {
                 return new rocisa::StructuredModule(self);
             })
        .def("__reduce__", [](const rocisa::StructuredModule& self) {
            throw std::runtime_error("StructuredModule is not picklable");
        });

    nb::class_<rocisa::ValueEndif, rocisa::Item>(m_code, "ValueEndif")
        .def(nb::init<const std::string&>(), nb::arg("comment") = "")
        .def("__str__", &rocisa::ValueEndif::toString)
        .def("__deepcopy__",
             [](const rocisa::ValueEndif& self, nb::dict&) { return new rocisa::ValueEndif(self); })
        .def("__getstate__", [](const rocisa::ValueEndif& self) { return self.comment; })
        .def("__setstate__", [](rocisa::ValueEndif& self, const std::string& state) {
            new(&self) rocisa::ValueEndif(state);
        });

    nb::class_<rocisa::ValueIf, rocisa::Item>(m_code, "ValueIf")
        .def(nb::init<const std::string&>(), nb::arg("value"))
        .def("__str__", &rocisa::ValueIf::toString)
        .def("__deepcopy__",
             [](const rocisa::ValueIf& self, nb::dict&) { return new rocisa::ValueIf(self); })
        .def("__getstate__", [](const rocisa::ValueIf& self) { return self.value; })
        .def("__setstate__", [](rocisa::ValueIf& self, const std::string& value) {
            new(&self) rocisa::ValueIf(value);
        });

    nb::class_<rocisa::ValueElseIf, rocisa::Item>(m_code, "ValueElseIf")
        .def(nb::init<const std::string&>(), nb::arg("value"))
        .def("__str__", &rocisa::ValueElseIf::toString)
        .def("__deepcopy__",
             [](const rocisa::ValueElseIf& self, nb::dict&) {
                 return new rocisa::ValueElseIf(self);
             })
        .def("__getstate__", [](const rocisa::ValueElseIf& self) { return self.value; })
        .def("__setstate__", [](rocisa::ValueElseIf& self, const std::string& value) {
            new(&self) rocisa::ValueElseIf(value);
        });

    nb::class_<rocisa::ValueSet, rocisa::Item>(m_code, "ValueSet")
        .def(nb::init<const std::string&, int, int, int>(),
             nb::arg("name"),
             nb::arg("value"),
             nb::arg("offset") = 0,
             nb::arg("format") = 0)
        .def(nb::init<const std::string&, uint32_t, int, int>(),
             nb::arg("name"),
             nb::arg("value"),
             nb::arg("offset") = 0,
             nb::arg("format") = 0)
        .def(nb::init<const std::string&, const std::string&, int, int>(),
             nb::arg("name"),
             nb::arg("value"),
             nb::arg("offset") = 0,
             nb::arg("format") = 0)
        .def("__str__", &rocisa::ValueSet::toString)
        .def("__deepcopy__",
             [](const rocisa::ValueSet& self, nb::dict&) { return new rocisa::ValueSet(self); })
        .def("__getstate__",
             [](const rocisa::ValueSet& self) {
                 return std::make_tuple(self.name, self.ref, self.value, self.offset, self.format);
             })
        .def("__setstate__",
             [](rocisa::ValueSet& self,
                std::tuple<std::string, std::optional<std::string>, std::optional<int>, int, int>
                    t) {
                 auto ref   = std::get<1>(t);
                 auto value = std::get<2>(t);
                 if(ref.has_value())
                     new(&self) rocisa::ValueSet(
                         std::get<0>(t), ref.value(), std::get<3>(t), std::get<4>(t));
                 else
                     new(&self) rocisa::ValueSet(
                         std::get<0>(t), value.value(), std::get<3>(t), std::get<4>(t));
             });

    nb::class_<rocisa::RegSet, rocisa::ValueSet>(m_code, "RegSet")
        .def(nb::init<const std::string&, const std::string&, int, int>(),
             nb::arg("regType"),
             nb::arg("name"),
             nb::arg("value"),
             nb::arg("offset") = 0)
        .def(nb::init<const std::string&, const std::string&, const std::string&, int>(),
             nb::arg("regType"),
             nb::arg("name"),
             nb::arg("value"),
             nb::arg("offset") = 0)
        .def_rw("ref", &rocisa::RegSet::ref)
        .def_rw("value", &rocisa::RegSet::value)
        .def_rw("offset", &rocisa::RegSet::offset)
        .def("__deepcopy__",
             [](const rocisa::RegSet& self, nb::dict&) { return new rocisa::RegSet(self); })
        .def("__getstate__",
             [](const rocisa::RegSet& self) {
                 return std::make_tuple(
                     self.regType, self.name, self.ref, self.value, self.offset, self.format);
             })
        .def("__setstate__",
             [](rocisa::RegSet& self,
                std::tuple<std::string,
                           std::string,
                           std::optional<std::string>,
                           std::optional<int>,
                           int,
                           int> t) {
                 auto ref   = std::get<2>(t);
                 auto value = std::get<3>(t);
                 if(ref.has_value())
                     new(&self) rocisa::RegSet(
                         std::get<0>(t), std::get<1>(t), ref.value(), std::get<4>(t));
                 else
                     new(&self) rocisa::RegSet(
                         std::get<0>(t), std::get<1>(t), value.value(), std::get<4>(t));
                 self.format = std::get<5>(t);
             });

    nb::class_<rocisa::BitfieldUnion>(m_code, "BitfieldUnion")
        .def("__str__", &rocisa::BitfieldUnion::toString)
        .def("getValue", &rocisa::BitfieldUnion::getValue)
        .def("desc", &rocisa::BitfieldUnion::desc);

    nb::class_<rocisa::SignatureCodeMeta, rocisa::Item>(m_code, "SignatureCodeMeta")
        .def(nb::init<const std::string&, int, int, int, const std::string&, int, int>(),
             nb::arg("name"),
             nb::arg("kernArgsVersion"),
             nb::arg("groupSegSize"),
             nb::arg("flatWgSize"),
             nb::arg("codeObjectVersion"),
             nb::arg("totalVgprs") = 0,
             nb::arg("totalSgprs") = 0)
        .def("setGprs", &rocisa::SignatureCodeMeta::setGprs)
        .def_ro("offset", &rocisa::SignatureCodeMeta::offset)
        .def("addArg",
             &rocisa::SignatureCodeMeta::addArg,
             nb::arg("name"),
             nb::arg("kind"),
             nb::arg("type"),
             nb::arg("addrSpaceQual") = std::nullopt)
        .def("__str__", &rocisa::SignatureCodeMeta::toString)
        .def("__deepcopy__",
             [](const rocisa::SignatureCodeMeta& self, nb::dict&) {
                 throw std::runtime_error("SignatureCodeMeta is not deepcopyable");
             })
        .def("__reduce__", [](const rocisa::SignatureCodeMeta& self) {
            throw std::runtime_error("SignatureCodeMeta is not picklable");
        });

    nb::class_<rocisa::SignatureBase, rocisa::Item>(m_code, "SignatureBase")
        .def(nb::init<const std::string&,
                      int,
                      const std::string&,
                      int,
                      const std::array<int, 3>&,
                      int,
                      int,
                      int,
                      int,
                      int,
                      int>(),
             nb::arg("kernelName"),
             nb::arg("kernArgsVersion"),
             nb::arg("codeObjectVersion"),
             nb::arg("groupSegmentSize"),
             nb::arg("sgprWorkGroup"),
             nb::arg("vgprWorkItem"),
             nb::arg("flatWorkGroupSize"),
             nb::arg("totalVgprs")      = 0,
             nb::arg("totalAgprs")      = 0,
             nb::arg("totalSgprs")      = 0,
             nb::arg("numSgprPreload")  = 0)
        .def("setGprs", &rocisa::SignatureBase::setGprs)
        .def_prop_ro("offset",
                     [](const rocisa::SignatureBase& self) { return self.codeMeta.offset; })
        .def("addArg",
             &rocisa::SignatureBase::addArg,
             nb::arg("name"),
             nb::arg("kind"),
             nb::arg("type"),
             nb::arg("addrSpaceQual") = std::nullopt)
        .def("addDescriptionTopic", &rocisa::SignatureBase::addDescriptionTopic)
        .def("addDescriptionBlock", &rocisa::SignatureBase::addDescriptionBlock)
        .def("addDescription", &rocisa::SignatureBase::addDescription)
        .def("getNextFreeVgpr", &rocisa::SignatureBase::getNextFreeVgpr)
        .def("getNextFreeSgpr", &rocisa::SignatureBase::getNextFreeSgpr)
        .def("clearDescription", &rocisa::SignatureBase::clearDescription)
        .def("__str__", &rocisa::SignatureBase::toString)
        .def("__deepcopy__",
             [](const rocisa::SignatureBase& self, nb::dict&) {
                 throw std::runtime_error("SignatureBase is not deepcopyable");
             })
        .def("__reduce__", [](const rocisa::SignatureBase& self) {
            throw std::runtime_error("SignatureBase is not picklable");
        });

    nb::class_<rocisa::KernelBody, rocisa::Item>(m_code, "KernelBody")
        .def(nb::init<const std::string&>(), nb::arg("name"))
        .def_rw("body", &rocisa::KernelBody::body)
        .def_rw("totalVgprs", &rocisa::KernelBody::totalVgprs)
        .def_rw("totalAgprs", &rocisa::KernelBody::totalAgprs)
        .def_rw("totalSgprs", &rocisa::KernelBody::totalSgprs)
        .def("addSignature", &rocisa::KernelBody::addSignature)
        .def("addBody", &rocisa::KernelBody::addBody)
        .def("setGprs",
             &rocisa::KernelBody::setGprs,
             nb::arg("totalVgprs"),
             nb::arg("totalAgprs"),
             nb::arg("totalSgprs"))
        .def("getNextFreeVgpr", &rocisa::KernelBody::getNextFreeVgpr)
        .def("getNextFreeSgpr", &rocisa::KernelBody::getNextFreeSgpr)
        .def("__str__", &rocisa::KernelBody::toString)
        .def("__deepcopy__",
             [](const rocisa::KernelBody& self, nb::dict&) {
                 throw std::runtime_error("KernelBody is not deepcopyable");
             })
        .def("__reduce__", [](const rocisa::KernelBody& self) {
            throw std::runtime_error("KernelBody is not picklable");
        });

    m_code.def("SrdUpperValue", nb::overload_cast<const nb::tuple&>(&rocisa::SrdUpperValueTuple));
    m_code.def("SrdUpperValue", nb::overload_cast<const IsaVersion&>(&rocisa::SrdUpperValue));
}
