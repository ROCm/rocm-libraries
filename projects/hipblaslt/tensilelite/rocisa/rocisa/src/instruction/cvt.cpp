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
#include "instruction/cvt.hpp"

#include "deepcopy.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

void cvt_inst(nb::module_ m_inst)
{
    using rocisa::detail::deepcopyInstruction;

    nb::class_<rocisa::VCvtInstruction, rocisa::CommonInstruction>(m_inst, "VCvtInstruction")
        .def(nb::init<rocisa::CvtType,
                      const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::vector<InstructionInput>&,
                      const std::optional<rocisa::SDWAModifiers>,
                      const std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("cvtType"),
             nb::arg("dst"),
             nb::arg("srcs"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "");

    nb::class_<rocisa::VCvtF16toF32, rocisa::VCvtInstruction>(m_inst, "VCvtF16toF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtF16toF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtF32toF16, rocisa::VCvtInstruction>(m_inst, "VCvtF32toF16")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtF32toF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtPkF32toF16, rocisa::VCvtInstruction>(m_inst, "VCvtPkF32toF16")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtPkF32toF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtF32toU32, rocisa::VCvtInstruction>(m_inst, "VCvtF32toU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtF32toU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtU32toF32, rocisa::VCvtInstruction>(m_inst, "VCvtU32toF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtU32toF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtF64toU32, rocisa::VCvtInstruction>(m_inst, "VCvtF64toU32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtF64toU32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtU32toF64, rocisa::VCvtInstruction>(m_inst, "VCvtU32toF64")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtU32toF64>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtI32toF32, rocisa::VCvtInstruction>(m_inst, "VCvtI32toF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtI32toF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtF32toI32, rocisa::VCvtInstruction>(m_inst, "VCvtF32toI32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtF32toI32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtFP8toF32, rocisa::VCvtInstruction>(m_inst, "VCvtFP8toF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::optional<rocisa::VOP3PModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtFP8toF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtBF8toF32, rocisa::VCvtInstruction>(m_inst, "VCvtBF8toF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::optional<rocisa::VOP3PModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtBF8toF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtPkFP8toF32, rocisa::VCvtInstruction>(m_inst, "VCvtPkFP8toF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::optional<rocisa::VOP3PModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtPkFP8toF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtPkBF8toF32, rocisa::VCvtInstruction>(m_inst, "VCvtPkBF8toF32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const std::optional<rocisa::SDWAModifiers>&,
                      const std::optional<rocisa::VOP3PModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtPkBF8toF32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtPkF32toBF8, rocisa::VCvtInstruction>(m_inst, "VCvtPkF32toBF8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::optional<rocisa::VOP3PModifiers>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtPkF32toBF8>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtSRF32toFP8, rocisa::VCvtInstruction>(m_inst, "VCvtSRF32toFP8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::vector<int>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sels")    = std::vector<int>({}),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtSRF32toFP8>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtSRF32toBF8, rocisa::VCvtInstruction>(m_inst, "VCvtSRF32toBF8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::vector<int>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sels")    = std::vector<int>({}),
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtSRF32toBF8>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScaleSRPkF32toFP8, rocisa::VCvtInstruction>(m_inst, "VCvtScaleSRPkF32toFP8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const InstructionInput&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("scale"),
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScaleSRPkF32toFP8>,
             nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScalePkFP8toF16, rocisa::VCvtInstruction>(m_inst, "VCvtScalePkFP8toF16")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScalePkFP8toF16>,
             nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScalePkBF8toF16, rocisa::VCvtInstruction>(m_inst, "VCvtScalePkBF8toF16")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScalePkBF8toF16>,
             nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScaleFP8toF16, rocisa::VCvtInstruction>(m_inst, "VCvtScaleFP8toF16")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtScaleFP8toF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtFP8toF16, rocisa::VCvtInstruction>(m_inst, "VCvtFP8toF16")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtFP8toF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScalePkF16toFP8, rocisa::VCvtInstruction>(m_inst, "VCvtScalePkF16toFP8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScalePkF16toFP8>,
             nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScalePkF16toBF8, rocisa::VCvtInstruction>(m_inst, "VCvtScalePkF16toBF8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScalePkF16toBF8>,
             nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScaleSRF16toFP8, rocisa::VCvtInstruction>(m_inst, "VCvtScaleSRF16toFP8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScaleSRF16toFP8>,
             nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScaleSRF16toBF8, rocisa::VCvtInstruction>(m_inst, "VCvtScaleSRF16toBF8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScaleSRF16toBF8>,
             nb::rv_policy::copy);

    nb::class_<rocisa::VCvtPkF32toFP8, rocisa::VCvtInstruction>(m_inst, "VCvtPkF32toFP8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtPkF32toFP8>, nb::rv_policy::copy);

    nb::class_<rocisa::PVCvtBF16toFP32, rocisa::VCvtInstruction>(m_inst, "PVCvtBF16toFP32")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::PVCvtBF16toFP32>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtPkF32toBF16, rocisa::VCvtInstruction>(m_inst, "VCvtPkF32toBF16")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtPkF32toBF16>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtPkF32toFP16, rocisa::VCvtInstruction>(m_inst, "VCvtPkF32toFP16")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src0"),
             nb::arg("src1"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__", &deepcopyInstruction<rocisa::VCvtPkF32toFP16>, nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScalePk8F32toFP8, rocisa::VCvtInstruction>(m_inst, "VCvtScalePk8F32toFP8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScalePk8F32toFP8>,
             nb::rv_policy::copy);

    nb::class_<rocisa::VCvtScalePk8F32toBF8, rocisa::VCvtInstruction>(m_inst, "VCvtScalePk8F32toBF8")
        .def(nb::init<const std::shared_ptr<rocisa::RegisterContainer>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const InstructionInput&,
                      std::optional<rocisa::SDWAModifiers>,
                      std::optional<rocisa::VOP3PModifiers>,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("scale"),
             nb::arg("sdwa")    = std::nullopt,
             nb::arg("vop3")    = std::nullopt,
             nb::arg("comment") = "")
        .def("__deepcopy__",
             &deepcopyInstruction<rocisa::VCvtScalePk8F32toBF8>,
             nb::rv_policy::copy);
}
