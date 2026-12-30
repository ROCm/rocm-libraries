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
#include "instruction/instruction.hpp"
#include "instruction/common.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/bind_vector.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <nanobind/trampoline.h>

namespace nb = nanobind;

namespace rocisa
{
    struct PyInstruction : public Instruction
    {
        NB_TRAMPOLINE(Instruction, 0);
        std::vector<InstructionInput> getParams() const override
        {
            NB_OVERRIDE_PURE(getParams);
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            NB_OVERRIDE_PURE(getDstParams);
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            NB_OVERRIDE_PURE(getSrcParams);
        }
    };

    struct PyCompositeInstruction : public CompositeInstruction
    {
        NB_TRAMPOLINE(CompositeInstruction, 0);
        std::vector<std::shared_ptr<Instruction>> setupInstructions() const override
        {
            NB_OVERRIDE_PURE(setupInstructions);
        }
    };
}

void common_inst(nb::module_ m);
void branch_inst(nb::module_ m);
void cmp_inst(nb::module_ m);
void cvt_inst(nb::module_ m);
void mem_inst(nb::module_ m);
void mfma_inst(nb::module_ m);
void ext_inst(nb::module_ m);

using InstructionInputVector = std::vector<InstructionInput>;

NB_MAKE_OPAQUE(InstructionInputVector);

void init_inst(nb::module_ m)
{
    auto m_inst = m.def_submodule("instruction", "rocIsa instructions submodule.");

    nb::bind_vector<InstructionInputVector>(
        m_inst, "InstructionInputVector", "A vector of InstructionInputs.");

    // Base class
    nb::enum_<rocisa::GirActionKind>(m_inst, "GirActionKind")
        .value("Other", rocisa::GirActionKind::Other)
        .value("Ds", rocisa::GirActionKind::Ds)
        .value("Tensor", rocisa::GirActionKind::Tensor)
        .value("Wmma", rocisa::GirActionKind::Wmma)
        .value("Fence", rocisa::GirActionKind::Fence)
        .value("Anchor", rocisa::GirActionKind::Anchor);

    nb::class_<rocisa::Instruction, rocisa::Item, rocisa::PyInstruction>(m_inst, "Instruction")
        .def(nb::init<rocisa::InstType, const std::string&>())
        .def_rw("instType", &rocisa::Instruction::instType)
        .def_rw("comment", &rocisa::Instruction::comment)
        // gfx1250 logical-IR (stage-2): exp-coeff hex marker set by Python
        // Activation.MarkExpCoeffForPeephole (see Instruction::hexExpCoeff).
        .def_rw("hexExpCoeff", &rocisa::Instruction::hexExpCoeff)
        .def_rw("memToken", &rocisa::Instruction::m_memToken)
        // None clears it: the member is a shared_ptr whose absence is meaningful, so a caller that
        // wants no token must be able to say so.
        .def("setMemToken", &rocisa::Instruction::setMemToken, nb::arg("token").none())
        .def("getMemToken", &rocisa::Instruction::getMemToken)
        .def(
            "setGirActionData",
            [](rocisa::Instruction&  self,
               uint64_t              actionId,
               uint64_t              anchorAction,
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
        .def("clearGirActionData", &rocisa::Instruction::clearGirActionData)
        .def("getGirActionData",
             [](const rocisa::Instruction& self) -> nb::object {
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
                 result["accesses"] = std::move(accesses);
                 return std::move(result);
             })
        .def("setInlineAsm", &rocisa::Instruction::setInlineAsm)
        .def("getParams", &rocisa::Instruction::getParams)
        .def("preStr", &rocisa::Instruction::preStr)
        .def("__str__", &rocisa::Instruction::toString)
        .def("__deepcopy__",
             [](const rocisa::Instruction& self, const nb::dict&) {
                 throw std::runtime_error("Deepcopy not supported for Instruction");
                 return nullptr;
             })
        .def("__reduce__", [](const rocisa::Instruction& self) {
            throw std::runtime_error("Pickling not supported for Instruction");
            return nullptr;
        });

    nb::class_<rocisa::CompositeInstruction, rocisa::Instruction>(m_inst, "CompositeInstruction")
        .def(nb::init<rocisa::InstType,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::vector<InstructionInput>&,
                      const std::string&>())
        .def_rw("dst", &rocisa::CompositeInstruction::dst)
        .def_rw("srcs", &rocisa::CompositeInstruction::srcs)
        .def("getInstructions", &rocisa::CompositeInstruction::getInstructions)
        .def("getParams", &rocisa::CompositeInstruction::getParams)
        .def("__str__", &rocisa::CompositeInstruction::toString);

    nb::class_<rocisa::CommonInstruction, rocisa::Instruction>(m_inst, "CommonInstruction")
        .def(nb::init<rocisa::InstType,
                      const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::vector<InstructionInput>&,
                      std::optional<rocisa::DPPModifiers>,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("instType"),
             nb::arg("dst"),
             nb::arg("srcs"),
             nb::arg("dpp")     = std::nullopt,
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def_rw("dst", &rocisa::CommonInstruction::dst)
        .def_rw("srcs", &rocisa::CommonInstruction::srcs)
        .def_rw("dpp", &rocisa::CommonInstruction::dpp)
        .def_rw("sdwa", &rocisa::CommonInstruction::sdwa)
        .def_rw("vop3", &rocisa::CommonInstruction::vop3)
        .def_rw("comment", &rocisa::CommonInstruction::comment)
        .def("setSrc",
             [](rocisa::CommonInstruction& self, size_t idx, const InstructionInput& src) {
                 self.srcs[idx] = src;
             })
        .def("getParams", &rocisa::CommonInstruction::getParams)
        .def("__str__", &rocisa::CommonInstruction::toString);

    nb::class_<rocisa::MacroInstruction, rocisa::Instruction>(m_inst, "MacroInstruction")
        .def(nb::init<const std::string&,
                      const std::vector<InstructionInput>&,
                      const std::string&>(),
             nb::arg("name"),
             nb::arg("args"),
             nb::arg("comment") = "")
        .def_rw("args", &rocisa::MacroInstruction::args)
        .def_rw("comment", &rocisa::MacroInstruction::comment)
        .def("setSrc",
             [](rocisa::MacroInstruction& self, size_t idx, const InstructionInput& arg) {
                 self.args[idx] = arg;
             })
        .def("getParams", &rocisa::MacroInstruction::getParams)
        .def("__str__", &rocisa::MacroInstruction::toString);

    // Instructions
    common_inst(m_inst);
    branch_inst(m_inst);
    cmp_inst(m_inst);
    cvt_inst(m_inst);
    mem_inst(m_inst);
    mfma_inst(m_inst);
    ext_inst(m_inst);
}
