// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Fusion (RFC 0023 F1-F4). Kernels declare hook points in their descriptor and call them in code;
// a fusion request (normalized by hipDNN from its graph) attaches a pointwise op chain to hooks.
// One emitter here fills every hook of every kernel.
#pragma once

#include "desc/descriptor.h"
#include "ir/ir.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace jitkc::fusion
{

struct HookDecl
{
    std::string name;
    bool prologue = true; // false = epilogue
    std::string param; // descriptor param the hook sits on
    std::vector<std::string> coords; // coordinate names the kernel passes at the hook
    std::string vectorAxis; // coordinate that advances across vector lanes (if values are vectors)
    ir::Scalar compute = ir::Scalar::F32; // precision of the fused chain (F4)
};

// Parses descriptor "fusion": {"prologues":[...], "epilogues":[...]}. Empty string on success.
std::string parseHooks(const std::string& descriptorJson, std::vector<HookDecl>& out);

/// One stride of a tensor operand's index: a constant or the name of an integer param (a
/// descriptor param such as "K", or a by-value fusion param bound at launch).
struct Stride
{
    int64_t constant = 1;
    std::string param; // empty: constant
};

struct Operand
{
    enum class Kind
    {
        NONE,
        CONSTANT, // not CONST: windows.h defines CONST as a macro
        SCALAR, // by-value fusion param
        TENSOR // pointer fusion param at sum(coord_i * stride_i) over hook coordinates (empty: element 0)
    } kind
        = Kind::NONE;
    double constant = 0.0;
    std::string param;
    std::vector<std::string> index; // hook coordinate names (TENSOR)
    std::vector<Stride> strides; // one per index entry
};

struct FusedOp
{
    // binary: add sub mul div min max (rhs; reverse = rhs op v)
    // unary: relu neg abs exp log sqrt rsqrt recip erf sigmoid tanh silu gelu gelu_tanh gelu_erf identity
    // with attributes: relu {lo, hi, slope}, clamp {lo, hi}, elu {alpha}, softplus {beta}, swish {beta}
    std::string op;
    Operand rhs; // binary ops
    bool reverse = false;
    std::map<std::string, Operand> attrs; // CONSTANT or SCALAR operands
};

struct ExtraParam
{
    std::string name;
    std::string type;
    ir::ParamAttrs attrs;
};

struct Request
{
    std::vector<ExtraParam> params;
    std::map<std::string, std::vector<FusedOp>> hooks;
    std::string canonical; // canonical JSON (part of the content key)
    bool empty() const
    {
        return hooks.empty();
    }
};

// Parses a fusion request and checks it against the kernel's declared hooks.
std::string parseRequest(const std::string& text, const std::vector<HookDecl>& hooks, Request& out);

// Applies the request's chain for `hook` to v. coords maps the hook's coordinate names to i32
// values; valid is the in-bounds predicate (null = always valid). Positions where valid is false
// keep v unchanged, so padding and partial-tile lanes stay zero (F2). Identity when nothing is attached.
ir::Value* apply(ir::Builder& b,
                 const HookDecl& hook,
                 const Request& req,
                 const std::map<std::string, ir::Value*>& params,
                 ir::Value* v,
                 const std::map<std::string, ir::Value*>& coords,
                 ir::Value* valid,
                 std::string& err);

} // namespace jitkc::fusion
