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
#include "instruction/extension.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

void ext_inst(nb::module_ m)
{
    // 3-contiguous overloads
    m.def("SLongBranch",
          static_cast<std::shared_ptr<rocisa::Module>(*)(const rocisa::Label&, rocisa::ContinuousRegister&, const std::string&, const std::string&)>(&rocisa::SLongBranch),
          nb::arg("label"),
          nb::arg("tmpSgprRes"),
          nb::arg("positiveLabelStr"),
          nb::arg("comment") = "");
    m.def("SGetPositivePCOffset",
          static_cast<std::shared_ptr<rocisa::Module>(*)(int, const rocisa::Label&, rocisa::ContinuousRegister&)>(&rocisa::SGetPositivePCOffset),
          nb::arg("sgprIdx"),
          nb::arg("label"),
          nb::arg("ContinuousRegister"));
    m.def("SLongBranchPositive",
          static_cast<std::shared_ptr<rocisa::Module>(*)(const rocisa::Label&, rocisa::ContinuousRegister&, const std::string&)>(&rocisa::SLongBranchPositive),
          nb::arg("label"),
          nb::arg("tmpSgprRes"),
          nb::arg("comment") = "");
    m.def("SLongBranchNegative",
          static_cast<std::shared_ptr<rocisa::Module>(*)(const rocisa::Label&, rocisa::ContinuousRegister&, const std::string&)>(&rocisa::SLongBranchNegative),
          nb::arg("label"),
          nb::arg("tmpSgprRes"),
          nb::arg("comment") = "");
    // Split-register overloads (2-aligned pair + 1 offset)
    m.def("SLongBranch",
          static_cast<std::shared_ptr<rocisa::Module>(*)(const rocisa::Label&, rocisa::ContinuousRegister&, rocisa::ContinuousRegister&, const std::string&, const std::string&)>(&rocisa::SLongBranch),
          nb::arg("label"),
          nb::arg("pcPair"),
          nb::arg("offSgpr"),
          nb::arg("positiveLabelStr"),
          nb::arg("comment") = "");
    m.def("SLongBranchPositive",
          static_cast<std::shared_ptr<rocisa::Module>(*)(const rocisa::Label&, rocisa::ContinuousRegister&, rocisa::ContinuousRegister&, const std::string&)>(&rocisa::SLongBranchPositive),
          nb::arg("label"),
          nb::arg("pcPair"),
          nb::arg("offSgpr"),
          nb::arg("comment") = "");
    m.def("SLongBranchNegative",
          static_cast<std::shared_ptr<rocisa::Module>(*)(const rocisa::Label&, rocisa::ContinuousRegister&, rocisa::ContinuousRegister&, const std::string&)>(&rocisa::SLongBranchNegative),
          nb::arg("label"),
          nb::arg("pcPair"),
          nb::arg("offSgpr"),
          nb::arg("comment") = "");
    m.def("SCLongBranchScc0",
          &rocisa::SCLongBranchScc0,
          nb::arg("label"),
          nb::arg("tmpSgprRes"),
          nb::arg("noBranchLabelStr"),
          nb::arg("positiveLabelStr"),
          nb::arg("posNeg")  = 0,
          nb::arg("comment") = "");
    m.def("SCLongBranchScc1",
          &rocisa::SCLongBranchScc1,
          nb::arg("label"),
          nb::arg("tmpSgprRes"),
          nb::arg("noBranchLabelStr"),
          nb::arg("positiveLabelStr"),
          nb::arg("posNeg")  = 0,
          nb::arg("comment") = "");
    m.def("SCLongBranchVccnz",
          &rocisa::SCLongBranchVccnz,
          nb::arg("label"),
          nb::arg("tmpSgprRes"),
          nb::arg("noBranchLabelStr"),
          nb::arg("positiveLabelStr"),
          nb::arg("posNeg")  = 0,
          nb::arg("comment") = "");
    m.def("SMulInt64to32",
          &rocisa::SMulInt64to32,
          nb::arg("dst0"),
          nb::arg("dst1"),
          nb::arg("src0"),
          nb::arg("src1"),
          nb::arg("tmpVgprRes"),
          nb::arg("hasSMulHi") = false,
          nb::arg("sign")      = false,
          nb::arg("comment")   = "");
    m.def("t16",
          &rocisa::t16,
          nb::arg("reg"),
          nb::arg("sel"),
          "NoSDWA-gated true16 half-select: tags reg .l/.h on true16, unchanged on legacy.");
    m.def("ECvtF16toF32",
          &rocisa::ECvtF16toF32,
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("sel"),
          nb::arg("comment") = "");
    m.def("ECvtF32toF16",
          &rocisa::ECvtF32toF16,
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("sel")     = nb::none(),
          nb::arg("comment") = "");
    m.def("ECvtPkFP8toF32",
          &rocisa::ECvtPkFP8toF32,
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("sel"),
          nb::arg("comment") = "");
    m.def("ECvtPkBF8toF32",
          &rocisa::ECvtPkBF8toF32,
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("sel"),
          nb::arg("comment") = "");
    m.def("ECvtFP8toF32",
          &rocisa::ECvtFP8toF32,
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("hiByte"),
          nb::arg("byteSelSyntax"),
          nb::arg("comment") = "");
    m.def("ECvtBF8toF32",
          &rocisa::ECvtBF8toF32,
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("hiByte"),
          nb::arg("byteSelSyntax"),
          nb::arg("comment") = "");
    m.def("EPackHiHalfB32",
          &rocisa::EPackHiHalfB32,
          nb::arg("dst"),
          nb::arg("srcHalf"),
          nb::arg("comment") = "pack two half Vgpr to one Vgpr");
    m.def("VCvtBF16toFP32",
          &rocisa::VCvtBF16toFP32,
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("vgprMask").none(),
          nb::arg("vi"),
          nb::arg("comment") = "");

    // Logical-IR neutral pack op (W5-S3): emitted caps-free by LocalRead and
    // expanded in place to the arch-specific convert chain via getInstructions().
    nb::class_<rocisa::CvtFp8ToF16Pack, rocisa::CompositeInstruction>(m, "CvtFp8ToF16Pack")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::string&>(),
             nb::arg("dstLo"),
             nb::arg("dstHi"),
             nb::arg("src"),
             nb::arg("cvtTemp").none() = nullptr,
             nb::arg("comment")        = "")
        .def("__deepcopy__", [](const rocisa::CvtFp8ToF16Pack& self, nb::dict&) {
            return new rocisa::CvtFp8ToF16Pack(self);
        });

    nb::class_<rocisa::CvtFp8ToF16Single, rocisa::CompositeInstruction>(m, "CvtFp8ToF16Single")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      bool,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("isEven")  = true,
             nb::arg("comment") = "")
        .def("__deepcopy__", [](const rocisa::CvtFp8ToF16Single& self, nb::dict&) {
            return new rocisa::CvtFp8ToF16Single(self);
        });

    nb::class_<rocisa::CvtFp8ToF16PkInplace, rocisa::CompositeInstruction>(m, "CvtFp8ToF16PkInplace")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::vector<int>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("cvtTemp").none() = nullptr,
             nb::arg("sfOpSel")        = std::vector<int>{},
             nb::arg("comment")        = "")
        .def("__deepcopy__", [](const rocisa::CvtFp8ToF16PkInplace& self, nb::dict&) {
            return new rocisa::CvtFp8ToF16PkInplace(self);
        });

    // Arch-neutral cross-lane readfirstlane (CrosslaneWait hazard family, W3):
    // emitted caps-free by KernelWriterAssembly.lwaFirstOffset and expanded in the
    // rocisa lowering (compositeToInstruction) to [s_nop?, v_readfirstlane_b32].
    nb::class_<rocisa::VReadfirstlaneB32Crosslane, rocisa::CompositeInstruction>(
        m, "VReadfirstlaneB32Crosslane")
        .def(nb::init<const std::shared_ptr<rocisa::Container>&,
                      const std::shared_ptr<rocisa::Container>&,
                      const std::string&>(),
             nb::arg("dst"),
             nb::arg("src"),
             nb::arg("comment") = "")
        .def("__deepcopy__", [](const rocisa::VReadfirstlaneB32Crosslane& self, nb::dict&) {
            return new rocisa::VReadfirstlaneB32Crosslane(self);
        });

    nb::class_<rocisa::SNopCrosslaneWait, rocisa::CompositeInstruction>(m, "SNopCrosslaneWait")
        .def(nb::init<const std::string&>(), nb::arg("comment") = "")
        .def("__deepcopy__", [](const rocisa::SNopCrosslaneWait& self, nb::dict&) {
            return new rocisa::SNopCrosslaneWait(self);
        });

    nb::class_<rocisa::SNopTransOpWait, rocisa::CompositeInstruction>(m, "SNopTransOpWait")
        .def(nb::init<const std::string&>(), nb::arg("comment") = "")
        .def("__deepcopy__", [](const rocisa::SNopTransOpWait& self, nb::dict&) {
            return new rocisa::SNopTransOpWait(self);
        });

    nb::class_<rocisa::SNopSdwaWait, rocisa::CompositeInstruction>(m, "SNopSdwaWait")
        .def(nb::init<const std::string&>(), nb::arg("comment") = "")
        .def("__deepcopy__", [](const rocisa::SNopSdwaWait& self, nb::dict&) {
            return new rocisa::SNopSdwaWait(self);
        });
}
