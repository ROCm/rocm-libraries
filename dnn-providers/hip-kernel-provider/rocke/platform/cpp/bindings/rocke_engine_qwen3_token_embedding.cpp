// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_qwen3_token_embedding.cpp -- pybind11 binding of the
 * gfx1250 token-embedding gather twin (instances/gfx1250/qwen3_token_embedding.cpp).
 * Mirrors rocke/instances/gfx1250/qwen3_token_embedding.py and is routed to by
 * rocke/instances/gfx1250/qwen3_token_embedding_bridge.py.
 *
 * register_qwen3_token_embedding(m) adds
 *   qwen3_token_embedding_{lower_llvm,serialize_ir,verify}(spec: dict, arch)
 *
 * The spec dict carries Qwen3TokenEmbeddingSpec's fields by name
 * (hidden, dtype, vec, block_size, name), as the spec holds them; an absent
 * field keeps the Python default and an unknown key is a TypeError.
 *
 * The Python builder reads its fields by duck typing (compare, %, //, int(),
 * str formatting, join, the attribute recorded as given). The binding therefore
 * starts by calling the bridge module's native_inputs(), which runs those same
 * Python steps on the raw values in the builder's order: a value Python refuses
 * is refused with Python's own exception, and one it accepts is converted as
 * Python converts it (see the module docstring there, including the few
 * NotImplementedError cases of what a C struct or string cannot carry). What it
 * returns -- ints, the dtype, an optional Python-formatted kernel name and the
 * block_size attribute as Python records it -- is built by the twin:
 *
 *   __post_init__ (spec_validate), the arch (arch_supported), the build.
 *
 * The first two report into a caller-owned buffer, so the whole text arrives:
 * the unknown-arch reason is longer than the builder's ROCKE_ERR_MSG_CAP error
 * record, which would cut it. The lowering reads the attribute as an int, as
 * Python's does (KernelDef.max_workgroup_size is int(attr)); serialize records
 * it as given, and refuses (ValueError, Python's text) one the serializer
 * cannot encode.
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/arch_target.h"
#include "rocke/instance_qwen3_token_embedding.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

namespace
{

/* The converted inputs of one call, owning the strings the structs point at. */
struct Inputs
{
    rocke_qwen3_token_embedding_spec_t spec = rocke_qwen3_token_embedding_spec_default();
    rocke_qwen3_token_embedding_build_opts_t opts{};
    std::string dtype;
    std::string name;
    std::string kernel_name;
    std::string attr_str;
    std::string arch;
    std::string attr_error;
    bool has_attr_error = false;
    int attr_kind = ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_INT;

    Inputs(const py::dict& fields, const py::object& arch_in)
    {
        py::dict n = py::module_::import("rocke.instances.gfx1250.qwen3_token_embedding_bridge")
                         .attr("native_inputs")(fields, arch_in);
        py::dict s = n["spec"];
        spec.hidden = s["hidden"].cast<int>();
        dtype = s["dtype"].cast<std::string>();
        spec.dtype = dtype.c_str();
        spec.vec = s["vec"].cast<int>();
        spec.block_size = s["block_size"].cast<int>();
        if(s["name"].is_none())
            spec.name = nullptr;
        else
        {
            name = s["name"].cast<std::string>();
            spec.name = name.c_str();
        }
        if(!n["kernel_name"].is_none())
        {
            kernel_name = n["kernel_name"].cast<std::string>();
            opts.kernel_name = kernel_name.c_str();
        }
        const std::string kind = n["attr_kind"].cast<std::string>();
        if(kind == "bool")
        {
            attr_kind = ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_BOOL;
            opts.block_attr_bool = n["attr_value"].cast<bool>();
        }
        else if(kind == "float")
        {
            attr_kind = ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_FLOAT;
            opts.block_attr_float = n["attr_value"].cast<double>();
        }
        else if(kind == "str")
        {
            attr_kind = ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_STR;
            attr_str = n["attr_value"].cast<std::string>();
            opts.block_attr_str = attr_str.c_str();
        }
        if(!n["attr_error"].is_none())
        {
            has_attr_error = true;
            attr_error = n["attr_error"].cast<std::string>();
        }
        arch = n["arch"].cast<std::string>();
    }
};

/* Build the kernel the way the Python builder does (spec, arch, build, each
 * refusing with the Python's type and text) and hand it to `consume`. The
 * attribute is recorded as Python does for serialize / verify (`attr_mode`);
 * the lowering reads it as an int. */
template <typename Consume>
auto with_kernel(
    const py::dict& d,
    const py::object& arch_in,
    const char* fn,
    int attr_mode, /* 0: int (lowering), 1: as recorded, 2: and refuse as serialize does */
    Consume consume)
{
    Inputs in(d, arch_in);
    char reason[1024];
    reason[0] = '\0';
    if(!rocke_qwen3_token_embedding_spec_validate(&in.spec, reason, sizeof reason))
        throw py::value_error(reason);
    /* The unknown-arch reason embeds the arch string twice repr-escaped (at
     * most 5x its length: a control byte is \xNN in repr(arch) and its
     * backslash doubles again in the message's repr): the buffer is sized from
     * it. */
    std::vector<char> arch_reason(rocke_unknown_arch_reason_cap(in.arch.c_str()), '\0');
    if(!rocke_qwen3_token_embedding_arch_supported(
           in.arch.c_str(), arch_reason.data(), arch_reason.size()))
        rocke_bind::refuse_not_implemented(arch_reason.data());
    in.opts.block_attr_kind = attr_mode != 0 ? in.attr_kind : ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_INT;
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k
        = rocke_build_qwen3_token_embedding_ex(&b, &in.spec, in.arch.c_str(), &in.opts);
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw py::value_error(err ? err : "invalid spec");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    if(attr_mode == 2 && in.has_attr_error)
        throw py::value_error(in.attr_error);
    return consume(k, in.arch);
}

std::string lower_llvm(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.qwen3_token_embedding_lower_llvm";
    return with_kernel(d, arch, fn, 0, [&](rocke_kernel_def_t* k, const std::string& a) {
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        const auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), a.c_str(), &ll, err, sizeof(err));
        return rocke_bind::take_lowered(status, ll, err, fn);
    });
}

std::string serialize_ir(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.qwen3_token_embedding_serialize_ir";
    return with_kernel(d, arch, fn, 2, [&](rocke_kernel_def_t* k, const std::string&) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

std::vector<std::string> verify(const py::dict& d, const py::object& arch)
{
    return with_kernel(
        d,
        arch,
        "rocke_engine.qwen3_token_embedding_verify",
        1,
        [&](rocke_kernel_def_t* k, const std::string&) { return rocke_bind::verify_kernel(k); });
}

} // namespace

void register_qwen3_token_embedding(py::module_& m)
{
    m.def("qwen3_token_embedding_lower_llvm", &lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_token_embedding_serialize_ir", &serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_token_embedding_verify", &verify, py::arg("spec"), py::arg("arch"));
}
