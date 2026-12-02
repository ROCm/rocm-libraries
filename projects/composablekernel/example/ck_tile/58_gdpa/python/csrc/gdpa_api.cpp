// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gdpa_common.hpp"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "CK Tile GDPA PyTorch bindings";
    m.def("varlen_fwd",
          &ck_tile::gdpa::torch_api::varlen_fwd,
          "GDPA forward over jagged batches (group mode)",
          pybind11::arg("q"),
          pybind11::arg("k"),
          pybind11::arg("v"),
          pybind11::arg("cu_seqlens_q"),
          pybind11::arg("cu_seqlens_k"),
          pybind11::arg("max_seqlen_q"),
          pybind11::arg("max_seqlen_k"),
          pybind11::arg("scale"),
          pybind11::arg("activation"),
          pybind11::arg("out") = pybind11::none());
}
