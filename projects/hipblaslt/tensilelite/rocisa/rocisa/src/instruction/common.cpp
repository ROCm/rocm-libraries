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

#include "deepcopy.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

namespace nb = nanobind;

void common_inst(nb::module_ m_common)
{
    using rocisa::detail::deepcopyInstruction;

    nb::class_<rocisa::SAbsI32, rocisa::CommonInstruction>(m_common, "SAbsI32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAbsI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMaxI32, rocisa::CommonInstruction>(m_common, "SMaxI32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMaxI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMaxU32, rocisa::CommonInstruction>(m_common, "SMaxU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMaxU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMinI32, rocisa::CommonInstruction>(m_common, "SMinI32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMinI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMinU32, rocisa::CommonInstruction>(m_common, "SMinU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMinU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SAddI32, rocisa::CommonInstruction>(m_common, "SAddI32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAddI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SAddU32, rocisa::CommonInstruction>(m_common, "SAddU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAddU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SAddCU32, rocisa::CommonInstruction>(m_common, "SAddCU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAddCU32>, nb::rv_policy::copy);

    nb::class_<rocisa::_SAddU64, rocisa::CommonInstruction>(m_common, "_SAddU64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_SAddU64>, nb::rv_policy::copy);

    nb::class_<rocisa::SAddU64, rocisa::CompositeInstruction>(m_common, "SAddU64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAddU64>, nb::rv_policy::copy);

    nb::class_<rocisa::SMulI32, rocisa::CommonInstruction>(m_common, "SMulI32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMulI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMulHII32, rocisa::CommonInstruction>(m_common, "SMulHII32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMulHII32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMulHIU32, rocisa::CommonInstruction>(m_common, "SMulHIU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMulHIU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMulF32, rocisa::CommonInstruction>(m_common, "SMulF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMulF32>, nb::rv_policy::copy);

    nb::class_<rocisa::SAddF32, rocisa::CommonInstruction>(m_common, "SAddF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAddF32>, nb::rv_policy::copy);

    nb::class_<rocisa::SCvtF32U32, rocisa::CommonInstruction>(m_common, "SCvtF32U32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SCvtF32U32>, nb::rv_policy::copy);

    nb::class_<rocisa::SCvtU32F32, rocisa::CommonInstruction>(m_common, "SCvtU32F32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SCvtU32F32>, nb::rv_policy::copy);

    nb::class_<rocisa::VSRcpF32, rocisa::CommonInstruction>(m_common, "VSRcpF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VSRcpF32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMulU64, rocisa::CommonInstruction>(m_common, "SMulU64")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMulU64>, nb::rv_policy::copy);

    nb::class_<rocisa::SSubI32, rocisa::CommonInstruction>(m_common, "SSubI32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSubI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SSubU32, rocisa::CommonInstruction>(m_common, "SSubU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSubU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SSubBU32, rocisa::CommonInstruction>(m_common, "SSubBU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSubBU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SCSelectB32, rocisa::CommonInstruction>(m_common, "SCSelectB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SCSelectB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SCSelectB64, rocisa::CommonInstruction>(m_common, "SCSelectB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SCSelectB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SAndB32, rocisa::CommonInstruction>(m_common, "SAndB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAndB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SAndB64, rocisa::CommonInstruction>(m_common, "SAndB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAndB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SAndN2B32, rocisa::CommonInstruction>(m_common, "SAndN2B32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAndN2B32>, nb::rv_policy::copy);

    nb::class_<rocisa::SOrB32, rocisa::CommonInstruction>(m_common, "SOrB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SOrB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SXorB32, rocisa::CommonInstruction>(m_common, "SXorB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SXorB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SOrB64, rocisa::CommonInstruction>(m_common, "SOrB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SOrB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SSubU64, rocisa::CommonInstruction>(m_common, "SSubU64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSubU64>, nb::rv_policy::copy);

    nb::class_<rocisa::SGetPCB64, rocisa::CommonInstruction>(m_common, "SGetPCB64")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&, const std::string&>(),
             nb::arg("dst"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SGetPCB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SLShiftLeftB32, rocisa::CommonInstruction>(m_common, "SLShiftLeftB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SLShiftLeftB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SLShiftRightB32, rocisa::CommonInstruction>(m_common, "SLShiftRightB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")

        .def("__deepcopy__", &deepcopyInstruction<rocisa::SLShiftRightB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SLShiftLeftB64, rocisa::CommonInstruction>(m_common, "SLShiftLeftB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")

        .def("__deepcopy__", &deepcopyInstruction<rocisa::SLShiftLeftB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SLShiftRightB64, rocisa::CommonInstruction>(m_common, "SLShiftRightB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SLShiftRightB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SAShiftRightI32, rocisa::CommonInstruction>(m_common, "SAShiftRightI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAShiftRightI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SLShiftLeft1AddU32, rocisa::CommonInstruction>(m_common,
                                                                      "SLShiftLeft1AddU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SLShiftLeft1AddU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SLShiftLeft2AddU32, rocisa::CommonInstruction>(m_common,
                                                                      "SLShiftLeft2AddU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SLShiftLeft2AddU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SLShiftLeft3AddU32, rocisa::CommonInstruction>(m_common,
                                                                      "SLShiftLeft3AddU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SLShiftLeft3AddU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SLShiftLeft4AddU32, rocisa::CommonInstruction>(m_common,
                                                                      "SLShiftLeft4AddU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SLShiftLeft4AddU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SSetMask, rocisa::CommonInstruction>(m_common, "SSetMask")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSetMask>, nb::rv_policy::copy);

    nb::class_<rocisa::SMovB32, rocisa::CommonInstruction>(m_common, "SMovB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMovB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMovB64, rocisa::CommonInstruction>(m_common, "SMovB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMovB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SCMovB32, rocisa::CommonInstruction>(m_common, "SCMovB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SCMovB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SCMovB64, rocisa::CommonInstruction>(m_common, "SCMovB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SCMovB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SFf1B32, rocisa::CommonInstruction>(m_common, "SFf1B32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SFf1B32>, nb::rv_policy::copy);

    nb::class_<rocisa::SBfeU32, rocisa::CommonInstruction>(m_common, "SBfeU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SBfeU32>, nb::rv_policy::copy);

    nb::class_<rocisa::SBfmB32, rocisa::CommonInstruction>(m_common, "SBfmB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SBfmB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SBfmB64, rocisa::CommonInstruction>(m_common, "SBfmB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SBfmB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SFlbitI32B32, rocisa::CommonInstruction>(m_common, "SFlbitI32B32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SFlbitI32B32>, nb::rv_policy::copy);

    nb::class_<rocisa::SMovkI32, rocisa::CommonInstruction>(m_common, "SMovkI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SMovkI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SSExtI16toI32, rocisa::CommonInstruction>(m_common, "SSExtI16toI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSExtI16toI32>, nb::rv_policy::copy);

    nb::class_<rocisa::SAndSaveExecB32, rocisa::CommonInstruction>(m_common, "SAndSaveExecB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAndSaveExecB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SAndSaveExecB64, rocisa::CommonInstruction>(m_common, "SAndSaveExecB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SAndSaveExecB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SOrSaveExecB32, rocisa::CommonInstruction>(m_common, "SOrSaveExecB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SOrSaveExecB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SOrSaveExecB64, rocisa::CommonInstruction>(m_common, "SOrSaveExecB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SOrSaveExecB64>, nb::rv_policy::copy);

    nb::class_<rocisa::SSetPrior, rocisa::Instruction>(m_common, "SSetPrior")
        .def(nb::init<int, const std::string&>(), nb::arg("prior"), nb::arg("comment") = "")
        .def("getParams", &rocisa::SSetPrior::getParams)
        .def("__str__", &rocisa::SSetPrior::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSetPrior>, nb::rv_policy::copy);

    nb::class_<rocisa::SBarrier, rocisa::Instruction>(m_common, "SBarrier")
        .def(nb::init<bool, bool, bool, const std::string&, int>(),
             nb::arg("separate") = false,
             nb::arg("wait") = false,
             nb::arg("clusterBarrier") = false,
             nb::arg("comment") = "",
             nb::arg("tensorcnt") = -1)
        .def_prop_ro("tensorcnt", &rocisa::SBarrier::getTensorcnt)
        .def("getParams", &rocisa::SBarrier::getParams)
        .def("__str__", &rocisa::SBarrier::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SBarrier>, nb::rv_policy::copy);

    nb::class_<rocisa::SBarrierSignalIsFirst, rocisa::Instruction>(m_common,
                                                                   "SBarrierSignalIsFirst")
        .def(nb::init<bool, const std::string&>(),
             nb::arg("clusterBarrier") = false,
             nb::arg("comment") = "")
        .def("getParams", &rocisa::SBarrierSignalIsFirst::getParams)
        .def("__str__", &rocisa::SBarrierSignalIsFirst::toString)
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::SBarrierSignalIsFirst>,
             nb::rv_policy::copy);

    nb::class_<rocisa::SSchedulingFence, rocisa::Instruction>(m_common, "SSchedulingFence")
        .def(nb::init<const std::string&>(), nb::arg("comment") = "")
        .def("getParams", &rocisa::SSchedulingFence::getParams)
        .def("__str__", &rocisa::SSchedulingFence::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSchedulingFence>, nb::rv_policy::copy);

    nb::class_<rocisa::SDcacheWb, rocisa::Instruction>(m_common, "SDcacheWb")
        .def(nb::init<const std::string&>(), nb::arg("comment") = "")
        .def("getParams", &rocisa::SDcacheWb::getParams)
        .def("__str__", &rocisa::SDcacheWb::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SDcacheWb>, nb::rv_policy::copy);

    nb::class_<rocisa::GlobalWb, rocisa::Instruction>(m_common, "GlobalWb")
        .def(nb::init<rocisa::CacheScope, const std::string&>(),
             nb::arg("scope")   = rocisa::CacheScope::SCOPE_DEV,
             nb::arg("comment") = "")
        .def_rw("scope", &rocisa::GlobalWb::scope)
        .def("getParams", &rocisa::GlobalWb::getParams)
        .def("__str__", &rocisa::GlobalWb::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::GlobalWb>, nb::rv_policy::copy);

    nb::class_<rocisa::GlobalInv, rocisa::Instruction>(m_common, "GlobalInv")
        .def(nb::init<rocisa::CacheScope, const std::string&>(),
             nb::arg("scope")   = rocisa::CacheScope::SCOPE_DEV,
             nb::arg("comment") = "")
        .def_rw("scope", &rocisa::GlobalInv::scope)
        .def("getParams", &rocisa::GlobalInv::getParams)
        .def("__str__", &rocisa::GlobalInv::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::GlobalInv>, nb::rv_policy::copy);

    nb::class_<rocisa::SNop, rocisa::Instruction>(m_common, "SNop")
        .def(nb::init<int, const std::string&>(), nb::arg("waitState"), nb::arg("comment") = "")
        .def("getParams", &rocisa::SNop::getParams)
        .def("__str__", &rocisa::SNop::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SNop>, nb::rv_policy::copy);

    nb::class_<rocisa::VNop, rocisa::Instruction>(m_common, "VNop")
        .def(nb::init<int, const std::string&>(), nb::arg("count"), nb::arg("comment") = "")
        .def("getParams", &rocisa::VNop::getParams)
        .def("__str__", &rocisa::VNop::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VNop>, nb::rv_policy::copy);

    nb::class_<rocisa::SEndpgm, rocisa::Instruction>(m_common, "SEndpgm")
        .def(nb::init<const std::string&>(), nb::arg("comment") = "")
        .def("getParams", &rocisa::SEndpgm::getParams)
        .def("__str__", &rocisa::SEndpgm::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SEndpgm>, nb::rv_policy::copy);

    nb::class_<rocisa::STtraceData, rocisa::Instruction>(m_common, "STtraceData")
        .def(nb::init<const std::string&>(), nb::arg("comment") = "")
        .def("getParams", &rocisa::STtraceData::getParams)
        .def("__str__", &rocisa::STtraceData::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::STtraceData>, nb::rv_policy::copy);

    nb::class_<rocisa::SSleep, rocisa::Instruction>(m_common, "SSleep")
        .def(nb::init<const int, const std::string&>(), nb::arg("simm16"), nb::arg("comment") = "")
        .def("getParams", &rocisa::SSleep::getParams)
        .def("__str__", &rocisa::SSleep::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSleep>, nb::rv_policy::copy);

    nb::class_<rocisa::SSetVgprMsb, rocisa::Instruction>(m_common, "SSetVgprMsb")
        .def(nb::init<const int, const std::string&>(), nb::arg("simm16"), nb::arg("comment") = "")
        .def(nb::init<const int, const int, const int, const int, const std::string&>(),
             nb::arg("msbSrc0"), nb::arg("msbSrc1"), nb::arg("msbSrc2"), nb::arg("msbDst"), nb::arg("comment") = "")
        .def("getParams", &rocisa::SSetVgprMsb::getParams)
        .def("__str__", &rocisa::SSetVgprMsb::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSetVgprMsb>, nb::rv_policy::copy);

    nb::class_<rocisa::SGetRegB32, rocisa::CommonInstruction>(m_common, "SGetRegB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SGetRegB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SSendMsgRtnB32, rocisa::CommonInstruction>(m_common, "SSendMsgRtnB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSendMsgRtnB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SSetRegB32, rocisa::CommonInstruction>(m_common, "SSetRegB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSetRegB32>, nb::rv_policy::copy);

    nb::class_<rocisa::SSetRegIMM32B32, rocisa::CommonInstruction>(m_common, "SSetRegIMM32B32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SSetRegIMM32B32>, nb::rv_policy::copy);

    nb::class_<rocisa::_SWaitCnt, rocisa::Instruction>(m_common, "_SWaitCnt")
        .def(nb::init<int, int, const std::string&>(),
             nb::arg("lgkmcnt") = -1,
             nb::arg("vmcnt")   = -1,
             nb::arg("comment") = "")
        .def("getParams", &rocisa::_SWaitCnt::getParams)
        .def("__str__", &rocisa::_SWaitCnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_SWaitCnt>, nb::rv_policy::copy);

    nb::class_<rocisa::_SWaitCntVscnt, rocisa::Instruction>(m_common, "_SWaitCntVscnt")
        .def(nb::init<int, const std::string&>(), nb::arg("vscnt") = -1, nb::arg("comment") = "")
        .def("getParams", &rocisa::_SWaitCntVscnt::getParams)
        .def("__str__", &rocisa::_SWaitCntVscnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_SWaitCntVscnt>, nb::rv_policy::copy);

    nb::class_<rocisa::_SWaitStorecnt, rocisa::Instruction>(m_common, "_SWaitStorecnt")
        .def(nb::init<int, const std::string&>(), nb::arg("storecnt") = -1, nb::arg("comment") = "")
        .def("getParams", &rocisa::_SWaitStorecnt::getParams)
        .def("__str__", &rocisa::_SWaitStorecnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_SWaitStorecnt>, nb::rv_policy::copy);

    nb::class_<rocisa::_SWaitAsynccnt, rocisa::Instruction>(m_common, "_SWaitAsynccnt")
        .def(nb::init<int, const std::string&>(), nb::arg("asynccnt") = -1, nb::arg("comment") = "")
        .def("getParams", &rocisa::_SWaitAsynccnt::getParams)
        .def("__str__", &rocisa::_SWaitAsynccnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_SWaitAsynccnt>, nb::rv_policy::copy);

    nb::class_<rocisa::_SWaitLoadcnt, rocisa::Instruction>(m_common, "_SWaitLoadcnt")
        .def(nb::init<int, const std::string&>(), nb::arg("loadcnt") = -1, nb::arg("comment") = "")
        .def("getParams", &rocisa::_SWaitLoadcnt::getParams)
        .def("__str__", &rocisa::_SWaitLoadcnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_SWaitLoadcnt>, nb::rv_policy::copy);

    nb::class_<rocisa::_SWaitKMcnt, rocisa::Instruction>(m_common, "_SWaitKMcnt")
        .def(nb::init<int, const std::string&>(), nb::arg("kmcnt") = -1, nb::arg("comment") = "")
        .def("getParams", &rocisa::_SWaitKMcnt::getParams)
        .def("__str__", &rocisa::_SWaitKMcnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_SWaitKMcnt>, nb::rv_policy::copy);

    nb::class_<rocisa::_SWaitDscnt, rocisa::Instruction>(m_common, "_SWaitDscnt")
        .def(nb::init<int, const std::string&>(), nb::arg("dscnt") = -1, nb::arg("comment") = "")
        .def("getParams", &rocisa::_SWaitDscnt::getParams)
        .def("__str__", &rocisa::_SWaitDscnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_SWaitDscnt>, nb::rv_policy::copy);

    nb::class_<rocisa::SWaitXCnt, rocisa::Instruction>(m_common, "SWaitXCnt")
        .def(nb::init<int, const std::string&>(), nb::arg("xcnt") = 0, nb::arg("comment") = "")
        .def("getParams", &rocisa::SWaitXCnt::getParams)
        .def("__str__", &rocisa::SWaitXCnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SWaitXCnt>, nb::rv_policy::copy);

    nb::class_<rocisa::SWaitCnt, rocisa::CompositeInstruction>(m_common, "SWaitCnt")
        .def(nb::init<int, int, int, int, const std::string&, bool>(),
             nb::arg("vlcnt")    = -1,
             nb::arg("vscnt")    = -1,
             nb::arg("dscnt")    = -1,
             nb::arg("kmcnt")    = -1,
             nb::arg("comment")  = "",
             nb::arg("waitAll")  = false)
        .def_rw("vlcnt", &rocisa::SWaitCnt::vlcnt)
        .def_rw("vscnt", &rocisa::SWaitCnt::vscnt)
        .def_rw("dscnt", &rocisa::SWaitCnt::dscnt)
        .def_rw("kmcnt", &rocisa::SWaitCnt::kmcnt)
        .def_rw("comment", &rocisa::SWaitCnt::comment)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SWaitCnt>, nb::rv_policy::copy);

    nb::class_<rocisa::SWaitTensorcnt, rocisa::Instruction>(m_common, "SWaitTensorcnt")
        .def(nb::init<int, const std::string&>(), nb::arg("tensorcnt") = 0, nb::arg("comment") = "")
        .def("getParams", &rocisa::SWaitTensorcnt::getParams)
        .def("__str__", &rocisa::SWaitTensorcnt::toString)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SWaitTensorcnt>, nb::rv_policy::copy);

    nb::class_<rocisa::SWaitAlu, rocisa::Instruction>(m_common, "SWaitAlu")
        .def(nb::init<int, int, int, int, int, int, int, const std::string&>(),
             nb::arg("va_vdst")  = -1,
             nb::arg("va_sdst")  = -1,
             nb::arg("va_ssrc")  = -1,
             nb::arg("hold_cnt") = -1,
             nb::arg("vm_vsrc")  = -1,
             nb::arg("va_vcc")   = -1,
             nb::arg("sa_sdst")  = -1,
             nb::arg("comment")  = "")
        .def("getParams", &rocisa::SWaitAlu::getParams)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SWaitAlu>, nb::rv_policy::copy);

    nb::class_<rocisa::SDelayAlu, rocisa::Instruction>(m_common, "SDelayAlu")
        .def(nb::init<rocisa::DelayALUType,
                      int,
                      std::optional<int>,
                      std::optional<rocisa::DelayALUType>,
                      std::optional<int>,
                      const std::string&>(),
             nb::arg("instid0type"),
             nb::arg("instid0cnt"),
             nb::arg("instskipCnt") = std::nullopt,
             nb::arg("instid1type") = std::nullopt,
             nb::arg("instid1cnt")  = std::nullopt,
             nb::arg("comment")     = "")
        .def("getParams", &rocisa::SDelayAlu::getParams)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::SDelayAlu>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddF16, rocisa::CommonInstruction>(m_common, "VAddF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddF32, rocisa::CommonInstruction>(m_common, "VAddF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::DPPModifiers>,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("dpp")     = std::nullopt,
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddF64, rocisa::CommonInstruction>(m_common, "VAddF64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddF64>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddI32, rocisa::CommonInstruction>(m_common, "VAddI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddI32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddU32, rocisa::CommonInstruction>(m_common, "VAddU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddCOU32, rocisa::CommonInstruction>(m_common, "VAddCOU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("dst1"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddCOU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddCCOU32, rocisa::CommonInstruction>(m_common, "VAddCCOU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("dst1"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddCCOU32>, nb::rv_policy::copy);

    nb::class_<rocisa::_VAddNCU64, rocisa::CommonInstruction>(m_common, "_VAddNCU64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_VAddNCU64>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddNCU64, rocisa::CompositeInstruction>(m_common, "VAddNCU64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddNCU64>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddPKF16, rocisa::CommonInstruction>(m_common, "VAddPKF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddPKF16>, nb::rv_policy::copy);

    nb::class_<rocisa::_VAddPKF32, rocisa::CommonInstruction>(m_common, "_VAddPKF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_VAddPKF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddPKF32, rocisa::CompositeInstruction>(m_common, "VAddPKF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddPKF32>, nb::rv_policy::copy);

    nb::class_<rocisa::_VFmaPKF32, rocisa::CommonInstruction>(m_common, "_VFmaPKF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_VFmaPKF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VFmaPKF32, rocisa::CompositeInstruction>(m_common, "VFmaPKF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VFmaPKF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAdd3U32, rocisa::CommonInstruction>(m_common, "VAdd3U32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAdd3U32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulF16, rocisa::CommonInstruction>(m_common, "VMulF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulF32, rocisa::CommonInstruction>(m_common, "VMulF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulF64, rocisa::CommonInstruction>(m_common, "VMulF64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulF64>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulPKF16, rocisa::CommonInstruction>(m_common, "VMulPKF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulPKF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulPKF32S, rocisa::CommonInstruction>(m_common, "VMulPKF32S")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulPKF32S>, nb::rv_policy::copy);

    nb::class_<rocisa::_VMulPKF32, rocisa::CommonInstruction>(m_common, "_VMulPKF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_VMulPKF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulPKF32, rocisa::CompositeInstruction>(m_common, "VMulPKF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulPKF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulLOU32, rocisa::CommonInstruction>(m_common, "VMulLOU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulLOU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulHII32, rocisa::CommonInstruction>(m_common, "VMulHII32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulHII32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulHIU32, rocisa::CommonInstruction>(m_common, "VMulHIU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulHIU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulI32I24, rocisa::CommonInstruction>(m_common, "VMulI32I24")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulI32I24>, nb::rv_policy::copy);

    nb::class_<rocisa::VMulU32U24, rocisa::CommonInstruction>(m_common, "VMulU32U24")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMulU32U24>, nb::rv_policy::copy);

    nb::class_<rocisa::VSubF32, rocisa::CommonInstruction>(m_common, "VSubF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VSubF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VSubI32, rocisa::CommonInstruction>(m_common, "VSubI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VSubI32>, nb::rv_policy::copy);

    nb::class_<rocisa::VSubU32, rocisa::CommonInstruction>(m_common, "VSubU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VSubU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VSubCoU32, rocisa::CommonInstruction>(m_common, "VSubCoU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("dst1"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VSubCoU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMacF32, rocisa::CommonInstruction>(m_common, "VMacF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMacF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VDualFMACF32, rocisa::CommonInstruction>(m_common, "VDualFMACF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dstX"),
             nb::arg("src0X"),
             nb::arg("src1X"),
             nb::arg("dstY"),
             nb::arg("src0Y"),
             nb::arg("src1Y"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VDualFMACF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VDot2CF32F16, rocisa::CommonInstruction>(m_common, "VDot2CF32F16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VDot2CF32F16>, nb::rv_policy::copy);

    nb::class_<rocisa::VDot2CF32BF16, rocisa::CommonInstruction>(m_common, "VDot2CF32BF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VDot2CF32BF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VDot2F32F16, rocisa::CommonInstruction>(m_common, "VDot2F32F16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VDot2F32F16>, nb::rv_policy::copy);

    nb::class_<rocisa::VDot2F32BF16, rocisa::CommonInstruction>(m_common, "VDot2F32BF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VDot2F32BF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VFmaF16, rocisa::CommonInstruction>(m_common, "VFmaF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VFmaF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VFmaF32, rocisa::CommonInstruction>(m_common, "VFmaF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VFmaF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VFmaF64, rocisa::CommonInstruction>(m_common, "VFmaF64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VFmaF64>, nb::rv_policy::copy);

    nb::class_<rocisa::VFmaPKF16, rocisa::CommonInstruction>(m_common, "VFmaPKF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VFmaPKF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VFmaMixF32, rocisa::CommonInstruction>(m_common, "VFmaMixF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VFmaMixF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMadI32I24, rocisa::CommonInstruction>(m_common, "VMadI32I24")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMadI32I24>, nb::rv_policy::copy);

    nb::class_<rocisa::VMadU32U24, rocisa::CommonInstruction>(m_common, "VMadU32U24")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMadU32U24>, nb::rv_policy::copy);

    nb::class_<rocisa::VMadMixF32, rocisa::CommonInstruction>(m_common, "VMadMixF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMadMixF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VExpF16, rocisa::CommonInstruction>(m_common, "VExpF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VExpF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VExpF32, rocisa::CommonInstruction>(m_common, "VExpF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VExpF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VRcpF16, rocisa::CommonInstruction>(m_common, "VRcpF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VRcpF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VRcpF32, rocisa::CommonInstruction>(m_common, "VRcpF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VRcpF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VRcpIFlagF32, rocisa::CommonInstruction>(m_common, "VRcpIFlagF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VRcpIFlagF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VRcpF64, rocisa::CommonInstruction>(m_common, "VRcpF64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VRcpF64>, nb::rv_policy::copy);

    nb::class_<rocisa::VRsqF16, rocisa::CommonInstruction>(m_common, "VRsqF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VRsqF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VRsqF32, rocisa::CommonInstruction>(m_common, "VRsqF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VRsqF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VRsqIFlagF32, rocisa::CommonInstruction>(m_common, "VRsqIFlagF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VRsqIFlagF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMaxF16, rocisa::CommonInstruction>(m_common, "VMaxF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMaxF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VMaxF32, rocisa::CommonInstruction>(m_common, "VMaxF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMaxF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMaxF64, rocisa::CommonInstruction>(m_common, "VMaxF64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMaxF64>, nb::rv_policy::copy);

    nb::class_<rocisa::VMaxI32, rocisa::CommonInstruction>(m_common, "VMaxI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMaxI32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMaxPKF16, rocisa::CommonInstruction>(m_common, "VMaxPKF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMaxPKF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VMed3I32, rocisa::CommonInstruction>(m_common, "VMed3I32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMed3I32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMed3F32, rocisa::CommonInstruction>(m_common, "VMed3F32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMed3F32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMaximumMinimumF32, rocisa::CommonInstruction>(m_common,
                                                                      "VMaximumMinimumF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMaximumMinimumF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMinF16, rocisa::CommonInstruction>(m_common, "VMinF16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMinF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VMinF32, rocisa::CommonInstruction>(m_common, "VMinF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMinF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMinF64, rocisa::CommonInstruction>(m_common, "VMinF64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMinF64>, nb::rv_policy::copy);

    nb::class_<rocisa::VMinI32, rocisa::CommonInstruction>(m_common, "VMinI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMinI32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAndB32, rocisa::CommonInstruction>(m_common, "VAndB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAndB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAndOrB32, rocisa::CommonInstruction>(m_common, "VAndOrB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAndOrB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VNotB32, rocisa::CommonInstruction>(m_common, "VNotB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VNotB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VOrB32, rocisa::CommonInstruction>(m_common, "VOrB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VOrB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VXorB32, rocisa::CommonInstruction>(m_common, "VXorB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VXorB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VPrngB32, rocisa::CommonInstruction>(m_common, "VPrngB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VPrngB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCndMaskB32, rocisa::CommonInstruction>(m_common, "VCndMaskB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::SDWAModifiers>,
                      const std::string&,
                      std::optional<rocisa::DPPModifiers>>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2")    = std::make_shared<rocisa::VCC>(),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "",
             nb::arg("dpp")     = std::nullopt)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCndMaskB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCndMaskB16, rocisa::CommonInstruction>(m_common, "VCndMaskB16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2")    = std::make_shared<rocisa::VCC>(),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCndMaskB16>, nb::rv_policy::copy);

    nb::class_<rocisa::VLShiftLeftB16, rocisa::CommonInstruction>(m_common, "VLShiftLeftB16")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VLShiftLeftB16>, nb::rv_policy::copy);

    nb::class_<rocisa::VLShiftLeftB32, rocisa::CommonInstruction>(m_common, "VLShiftLeftB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VLShiftLeftB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VLShiftRightB32, rocisa::CommonInstruction>(m_common, "VLShiftRightB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VLShiftRightB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VLShiftLeftB64, rocisa::CommonInstruction>(m_common, "VLShiftLeftB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VLShiftLeftB64>, nb::rv_policy::copy);

    nb::class_<rocisa::VLShiftRightB64, rocisa::CommonInstruction>(m_common, "VLShiftRightB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VLShiftRightB64>, nb::rv_policy::copy);

    nb::class_<rocisa::_VLShiftLeftOrB32, rocisa::CommonInstruction>(m_common, "_VLShiftLeftOrB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_VLShiftLeftOrB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAShiftRightI32, rocisa::CommonInstruction>(m_common, "VAShiftRightI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAShiftRightI32>, nb::rv_policy::copy);

    nb::class_<rocisa::VLShiftLeftOrB32, rocisa::CompositeInstruction>(m_common, "VLShiftLeftOrB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VLShiftLeftOrB32>, nb::rv_policy::copy);

    nb::class_<rocisa::_VAddLShiftLeftU32, rocisa::CommonInstruction>(m_common,
                                                                      "_VAddLShiftLeftU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_VAddLShiftLeftU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAddLShiftLeftU32, rocisa::CompositeInstruction>(m_common,
                                                                        "VAddLShiftLeftU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAddLShiftLeftU32>, nb::rv_policy::copy);

    nb::class_<rocisa::_VLShiftLeftAddU32, rocisa::CommonInstruction>(m_common,
                                                                      "_VLShiftLeftAddU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_VLShiftLeftAddU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VLShiftLeftAddU32, rocisa::CompositeInstruction>(m_common,
                                                                        "VLShiftLeftAddU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("shiftHex"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VLShiftLeftAddU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMovB32, rocisa::CommonInstruction>(m_common, "VMovB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&,
                      const std::optional<rocisa::DPPModifiers>&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "",
             nb::arg("dpp")     = std::nullopt)
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMovB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VMovRelsD2B32, rocisa::CommonInstruction>(m_common, "VMovRelsD2B32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMovRelsD2B32>, nb::rv_policy::copy);

    nb::class_<rocisa::_VMovB64, rocisa::CommonInstruction>(m_common, "_VMovB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::_VMovB64>, nb::rv_policy::copy);

    nb::class_<rocisa::VMovB64, rocisa::CompositeInstruction>(m_common, "VMovB64")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VMovB64>, nb::rv_policy::copy);

    nb::class_<rocisa::VSwapB32, rocisa::CommonInstruction>(m_common, "VSwapB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VSwapB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VPermlane16SwapB32, rocisa::CommonInstruction>(m_common, "VPermlane16SwapB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VPermlane16SwapB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VPermlane32SwapB32, rocisa::CommonInstruction>(m_common, "VPermlane32SwapB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VPermlane32SwapB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VBfeI32, rocisa::CommonInstruction>(m_common, "VBfeI32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VBfeI32>, nb::rv_policy::copy);

    nb::class_<rocisa::VBfeU32, rocisa::CommonInstruction>(m_common, "VBfeU32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VBfeU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VBfiB32, rocisa::CommonInstruction>(m_common, "VBfiB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VBfiB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VPackF16toB32, rocisa::CommonInstruction>(m_common, "VPackF16toB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VPackF16toB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAccvgprReadB32, rocisa::CommonInstruction>(m_common, "VAccvgprReadB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAccvgprReadB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VAccvgprWrite, rocisa::CommonInstruction>(m_common, "VAccvgprWrite")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAccvgprWrite>, nb::rv_policy::copy);

    nb::class_<rocisa::VAccvgprWriteB32, rocisa::CommonInstruction>(m_common, "VAccvgprWriteB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VAccvgprWriteB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VReadfirstlaneB32, rocisa::CommonInstruction>(m_common, "VReadfirstlaneB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VReadfirstlaneB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VReadlaneB32, rocisa::CommonInstruction>(m_common, "VReadlaneB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VReadlaneB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VWritelaneB32, rocisa::CommonInstruction>(m_common, "VWritelaneB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VWritelaneB32>, nb::rv_policy::copy);

    nb::class_<rocisa::VRndneF32, rocisa::CommonInstruction>(m_common, "VRndneF32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VRndneF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VPermB32, rocisa::CommonInstruction>(m_common, "VPermB32")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("src2"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VPermB32>, nb::rv_policy::copy);
}
