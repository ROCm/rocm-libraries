#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Probe snippets for the AMDGPU intrinsic table (src/core/intrinsics.cpp).

One probe per intrinsic form: a jitkc.intrinsic call with operands of the exact LLVM types, immediate
operands as constants, the other operands runtime values (so nothing constant-folds), and the result
stored to memory (so O3 cannot delete the call before instruction selection: a probe whose result is
unused proves nothing). fuzz.py --intrinsic-matrix --probes runs them on every target class; with
JITKC_EXPERIMENT_NO_INTRINSIC_TABLE=1 the run measures where LLVM itself compiles each form, which is what
a table row may allow.

  intrinsic_probes.py write [--corpus DIR]   regenerate intrinsic_probes.json (DIR: LLVM .ll files whose
                                             calls give real signatures)
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "intrinsic_probes.json")
SCAL = {
    "half": "f16",
    "bfloat": "bf16",
    "float": "f32",
    "double": "f64",
    "i1": "i1",
    "i8": "i8",
    "i16": "i16",
    "i32": "i32",
    "i64": "i64",
}

# Hand-written forms (LLVM IntrinsicsAMDGPU.td signatures): name -> (result, [operand]), operand "T" for a
# runtime value of type T, "T=v" for an immediate.
HAND = {
    # transpose LDS reads, wave reductions, waits and LDS-direct loads that no corpus call covers
    "ds.read.tr8.b64.v2i32": ("<2 x i32>", ["ptr3"]),
    "ds.read.tr4.b64.v2i32": ("<2 x i32>", ["ptr3"]),
    "ds.read.tr6.b96.v3i32": ("<3 x i32>", ["ptr3"]),
    "ds.read.tr16.b64.v4i16": ("<4 x i16>", ["ptr3"]),
    "wave.reduce.umin.i32": ("i32", ["i32", "i32=0"]),
    "wave.reduce.umax.i32": ("i32", ["i32", "i32=0"]),
    "wave.reduce.min.i32": ("i32", ["i32", "i32=0"]),
    "wave.reduce.max.i32": ("i32", ["i32", "i32=0"]),
    "wave.reduce.add.i32": ("i32", ["i32", "i32=0"]),
    "wave.reduce.and.i32": ("i32", ["i32", "i32=0"]),
    "wave.reduce.or.i32": ("i32", ["i32", "i32=0"]),
    "wave.reduce.xor.i32": ("i32", ["i32", "i32=0"]),
    "wave.reduce.fadd.f32": ("float", ["float", "i32=0"]),
    "wave.reduce.fmax.f32": ("float", ["float", "i32=0"]),
    "alignbyte": ("i32", ["i32", "i32", "i32"]),
    "s.wqm.i32": ("i32", ["i32"]),
    "s.wqm.i64": ("i64", ["i64"]),
    "s.wait.event": ("void", ["i16=0"]),
    "s.wait.event.export.ready": ("void", []),
    "s.wait.loadcnt": ("void", ["i16=0"]),
    "s.wait.storecnt": ("void", ["i16=0"]),
    "s.wait.dscnt": ("void", ["i16=0"]),
    "s.wait.kmcnt": ("void", ["i16=0"]),
    "s.wait.expcnt": ("void", ["i16=0"]),
    "s.wait.asynccnt": ("void", ["i16=0"]),
    "s.wait.tensorcnt": ("void", ["i16=0"]),
    "s.waitcnt": ("void", ["i32=0"]),
    "global.load.lds:4": ("void", ["ptr1", "ptr3", "i32=4", "i32=0", "i32=0"]),
    "global.load.lds:2": ("void", ["ptr1", "ptr3", "i32=2", "i32=0", "i32=0"]),
    "global.load.lds:1": ("void", ["ptr1", "ptr3", "i32=1", "i32=0", "i32=0"]),
    "global.load.lds:12": ("void", ["ptr1", "ptr3", "i32=12", "i32=0", "i32=0"]),
    "global.load.lds:16": ("void", ["ptr1", "ptr3", "i32=16", "i32=0", "i32=0"]),
    "global.load.lds:3": ("void", ["ptr1", "ptr3", "i32=3", "i32=0", "i32=0"]),
    "mfma.i32.16x16x64.i8": (
        "<4 x i32>",
        ["<4 x i32>", "<4 x i32>", "<4 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.i32.32x32x32.i8": (
        "<16 x i32>",
        ["<4 x i32>", "<4 x i32>", "<16 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.16x16x32.fp8.bf8": (
        "<4 x float>",
        ["i64", "i64", "<4 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.16x16x32.bf8.fp8": (
        "<4 x float>",
        ["i64", "i64", "<4 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.32x32x16.fp8.bf8": (
        "<16 x float>",
        ["i64", "i64", "<16 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.32x32x16.bf8.fp8": (
        "<16 x float>",
        ["i64", "i64", "<16 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    # gfx1250 exact-fp32 WMMA (no corpus call): neg_a, A, neg_b, B, c_mod, C, reuse_a, reuse_b
    "wmma.f32.16x16x4.f32.v8f32.v2f32": (
        "<8 x float>",
        [
            "i1=false",
            "<2 x float>",
            "i1=false",
            "<2 x float>",
            "i16=0",
            "<8 x float>",
            "i1=false",
            "i1=false",
        ],
    ),
    "mfma.f32.16x16x8.xf32": (
        "<4 x float>",
        ["<2 x float>", "<2 x float>", "<4 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.32x32x4.xf32": (
        "<16 x float>",
        ["<2 x float>", "<2 x float>", "<16 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.scale.f32.16x16x128.f8f6f4.v8i32.v8i32": (
        "<4 x float>",
        [
            "<8 x i32>",
            "<8 x i32>",
            "<4 x float>",
            "i32=0",
            "i32=0",
            "i32=0",
            "i32",
            "i32=0",
            "i32",
        ],
    ),
    "mfma.scale.f32.32x32x64.f8f6f4.v8i32.v8i32": (
        "<16 x float>",
        [
            "<8 x i32>",
            "<8 x i32>",
            "<16 x float>",
            "i32=0",
            "i32=0",
            "i32=0",
            "i32",
            "i32=0",
            "i32",
        ],
    ),
    "cvt.pk.f32.fp8": ("<2 x float>", ["i32", "i1=false"]),
    "cvt.pk.f32.bf8": ("<2 x float>", ["i32", "i1=false"]),
    "cvt.scalef32.pk.f32.fp8": ("<2 x float>", ["i32", "float", "i1=false"]),
    "cvt.scalef32.pk.f32.bf8": ("<2 x float>", ["i32", "float", "i1=false"]),
    "cvt.scalef32.f32.fp8": ("float", ["i32", "float", "i32=0"]),
    "cvt.scalef32.f32.bf8": ("float", ["i32", "float", "i32=0"]),
    "cvt.scalef32.pk.fp8.f32": (
        "<2 x i16>",
        ["<2 x i16>", "float", "float", "float", "i1=false"],
    ),
    "cvt.scalef32.pk.bf8.f32": (
        "<2 x i16>",
        ["<2 x i16>", "float", "float", "float", "i1=false"],
    ),
    "raw.ptr.buffer.load.lds:4": (
        "void",
        ["ptr8", "ptr3", "i32=4", "i32", "i32", "i32=0", "i32=0"],
    ),
    "raw.ptr.buffer.load.lds:16": (
        "void",
        ["ptr8", "ptr3", "i32=16", "i32", "i32", "i32=0", "i32=0"],
    ),
    "global.load.async.to.lds.b32": ("void", ["ptr1", "ptr3", "i32=0", "i32=0"]),
    "global.load.async.to.lds.b64": ("void", ["ptr1", "ptr3", "i32=0", "i32=0"]),
    "cluster.id.x": ("i32", []),
    "cluster.workgroup.id.x": ("i32", []),
    "fdot2.f32.bf16": ("float", ["<2 x bfloat>", "<2 x bfloat>", "float", "i1=false"]),
    # existing rows the first pass had no form for
    "workitem.id.y": ("i32", []),
    "workitem.id.z": ("i32", []),
    "dispatch.id": ("i64", []),
    "div.scale.f32": ("float", ["float", "float", "i1=true"]),
    "div.fmas.f32": ("float", ["float", "float", "float", "i1"]),
    "div.fixup.f32": ("float", ["float", "float", "float"]),
    "strict.wqm.i32": ("i32", ["i32"]),
    "s.buffer.load.i32": ("i32", ["<4 x i32>", "i32", "i32=0"]),
    "raw.buffer.load.i32": ("i32", ["<4 x i32>", "i32", "i32", "i32=0"]),
    "raw.buffer.store.i32": ("void", ["i32", "<4 x i32>", "i32", "i32", "i32=0"]),
    "struct.ptr.buffer.load.i32": ("i32", ["ptr8", "i32", "i32", "i32", "i32=0"]),
    "struct.ptr.buffer.store.i32": (
        "void",
        ["i32", "ptr8", "i32", "i32", "i32", "i32=0"],
    ),
    "raw.ptr.buffer.atomic.add.i32": ("i32", ["i32", "ptr8", "i32", "i32=0", "i32=0"]),
    "s.setreg": ("void", ["i32=513", "i32"]),
    "permlane16.swap": ("{i32,i32}", ["i32", "i32", "i1=false", "i1=false"]),
    "permlane32.swap": ("{i32,i32}", ["i32", "i32", "i1=false", "i1=false"]),
    "mfma.f32.16x16x1f32": (
        "<16 x float>",
        ["float", "float", "<16 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.32x32x1f32": (
        "<32 x float>",
        ["float", "float", "<32 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.4x4x1f32": (
        "<4 x float>",
        ["float", "float", "<4 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.16x16x4f16": (
        "<16 x float>",
        ["<4 x half>", "<4 x half>", "<16 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.32x32x4f16": (
        "<32 x float>",
        ["<4 x half>", "<4 x half>", "<32 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.16x16x4bf16.1k": (
        "<16 x float>",
        ["<4 x i16>", "<4 x i16>", "<16 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.32x32x4bf16.1k": (
        "<32 x float>",
        ["<4 x i16>", "<4 x i16>", "<32 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    # gfx908 (CDNA1) forms: the original bf16 MFMAs (two bf16 per operand register, raw bits) and
    # the small i8 shapes
    "mfma.f32.32x32x2bf16": (
        "<32 x float>",
        ["<2 x i16>", "<2 x i16>", "<32 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.16x16x2bf16": (
        "<16 x float>",
        ["<2 x i16>", "<2 x i16>", "<16 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.4x4x2bf16": (
        "<4 x float>",
        ["<2 x i16>", "<2 x i16>", "<4 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.32x32x4bf16": (
        "<16 x float>",
        ["<2 x i16>", "<2 x i16>", "<16 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.f32.16x16x8bf16": (
        "<4 x float>",
        ["<2 x i16>", "<2 x i16>", "<4 x float>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.i32.32x32x4i8": (
        "<32 x i32>",
        ["i32", "i32", "<32 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.i32.16x16x4i8": (
        "<16 x i32>",
        ["i32", "i32", "<16 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.i32.4x4x4i8": (
        "<4 x i32>",
        ["i32", "i32", "<4 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.i32.32x32x8i8": (
        "<16 x i32>",
        ["i32", "i32", "<16 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.i32.16x16x16i8": (
        "<4 x i32>",
        ["i32", "i32", "<4 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.i32.32x32x16.i8": (
        "<16 x i32>",
        ["i64", "i64", "<16 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "mfma.i32.16x16x32.i8": (
        "<4 x i32>",
        ["i64", "i64", "<4 x i32>", "i32=0", "i32=0", "i32=0"],
    ),
    "smfmac.f32.16x16x32.f16": (
        "<4 x float>",
        ["<4 x half>", "<8 x half>", "<4 x float>", "i32", "i32=0", "i32=0"],
    ),
    "smfmac.f32.32x32x16.f16": (
        "<16 x float>",
        ["<4 x half>", "<8 x half>", "<16 x float>", "i32", "i32=0", "i32=0"],
    ),
    "smfmac.f32.16x16x32.bf16": (
        "<4 x float>",
        ["<4 x i16>", "<8 x i16>", "<4 x float>", "i32", "i32=0", "i32=0"],
    ),
    "smfmac.f32.32x32x16.bf16": (
        "<16 x float>",
        ["<4 x i16>", "<8 x i16>", "<16 x float>", "i32", "i32=0", "i32=0"],
    ),
    "wmma.f32.16x16x16.f16.v8f32.v16f16:gfx11": (
        "<8 x float>",
        ["<16 x half>", "<16 x half>", "<8 x float>"],
    ),
    "wmma.f32.16x16x16.f16.v8f32.v8f16:gfx12": (
        "<8 x float>",
        ["<8 x half>", "<8 x half>", "<8 x float>"],
    ),
    "wmma.f32.16x16x16.bf16.v8f32.v16i16:gfx11": (
        "<8 x float>",
        ["<16 x i16>", "<16 x i16>", "<8 x float>"],
    ),
    "wmma.f32.16x16x16.bf16.v8f32.v8i16:gfx12": (
        "<8 x float>",
        ["<8 x i16>", "<8 x i16>", "<8 x float>"],
    ),
    "wmma.f16.16x16x16.f16.v16f16.v16f16:gfx11": (
        "<16 x half>",
        ["<16 x half>", "<16 x half>", "<16 x half>", "i1=false"],
    ),
    "wmma.f16.16x16x16.f16.v8f16.v8f16:gfx12": (
        "<8 x half>",
        ["<8 x half>", "<8 x half>", "<8 x half>", "i1=false"],
    ),
    "wmma.bf16.16x16x16.bf16.v16i16.v16i16:gfx11": (
        "<16 x i16>",
        ["<16 x i16>", "<16 x i16>", "<16 x i16>", "i1=false"],
    ),
    "wmma.bf16.16x16x16.bf16.v8i16.v8i16:gfx12": (
        "<8 x i16>",
        ["<8 x i16>", "<8 x i16>", "<8 x i16>", "i1=false"],
    ),
    "wmma.i32.16x16x16.iu8.v8i32.v4i32:gfx11": (
        "<8 x i32>",
        ["i1=true", "<4 x i32>", "i1=true", "<4 x i32>", "<8 x i32>", "i1=false"],
    ),
    "wmma.i32.16x16x16.iu8.v8i32.v2i32:gfx12": (
        "<8 x i32>",
        ["i1=true", "<2 x i32>", "i1=true", "<2 x i32>", "<8 x i32>", "i1=false"],
    ),
    "wmma.i32.16x16x16.iu4.v8i32.v2i32:gfx11": (
        "<8 x i32>",
        ["i1=true", "<2 x i32>", "i1=true", "<2 x i32>", "<8 x i32>", "i1=false"],
    ),
    "wmma.i32.16x16x16.iu4.v8i32.i32:gfx12": (
        "<8 x i32>",
        ["i1=true", "i32", "i1=true", "i32", "<8 x i32>", "i1=false"],
    ),
    "wmma.i32.16x16x32.iu4.v8i32.v2i32": (
        "<8 x i32>",
        ["i1=true", "<2 x i32>", "i1=true", "<2 x i32>", "<8 x i32>", "i1=false"],
    ),
    "wmma.f32.16x16x16.fp8.fp8.v8f32.v2i32": (
        "<8 x float>",
        ["<2 x i32>", "<2 x i32>", "<8 x float>"],
    ),
    "wmma.f32.16x16x16.fp8.bf8.v8f32.v2i32": (
        "<8 x float>",
        ["<2 x i32>", "<2 x i32>", "<8 x float>"],
    ),
    "wmma.f32.16x16x16.bf8.fp8.v8f32.v2i32": (
        "<8 x float>",
        ["<2 x i32>", "<2 x i32>", "<8 x float>"],
    ),
    "wmma.f32.16x16x16.bf8.bf8.v8f32.v2i32": (
        "<8 x float>",
        ["<2 x i32>", "<2 x i32>", "<8 x float>"],
    ),
    # packed buffer atomics
    "raw.ptr.buffer.atomic.fadd.v2f16": (
        "<2 x half>",
        ["<2 x half>", "ptr8", "i32", "i32=0", "i32=0"],
    ),
    "raw.ptr.buffer.atomic.fadd.v2bf16": (
        "<2 x bfloat>",
        ["<2 x bfloat>", "ptr8", "i32", "i32=0", "i32=0"],
    ),
    "raw.ptr.buffer.atomic.fadd.f32": (
        "float",
        ["float", "ptr8", "i32", "i32=0", "i32=0"],
    ),
    # existing rows without a corpus form: lanes, math, scheduling
    "readlane.i32": ("i32", ["i32", "i32"]),
    "writelane.i32": ("i32", ["i32", "i32", "i32"]),
    "ds.permute": ("i32", ["i32", "i32"]),
    "ds.bpermute": ("i32", ["i32", "i32"]),
    "ds.swizzle": ("i32", ["i32", "i32=31"]),
    "mbcnt.lo": ("i32", ["i32", "i32"]),
    "ballot.i32": ("i32", ["i1"]),
    "ballot.i64": ("i64", ["i1"]),
    "icmp.i32.i32": ("i32", ["i32", "i32", "i32=32"]),
    "fcmp.i32.f32": ("i32", ["float", "float", "i32=1"]),
    "update.dpp.i32": (
        "i32",
        ["i32", "i32", "i32=273", "i32=15", "i32=15", "i1=false"],
    ),
    "mov.dpp.i32": ("i32", ["i32", "i32=273", "i32=15", "i32=15", "i1=false"]),
    "mov.dpp8.i32": ("i32", ["i32", "i32=0"]),
    "permlane16.i32": ("i32", ["i32", "i32", "i32", "i32", "i1=false", "i1=false"]),
    "permlanex16.i32": ("i32", ["i32", "i32", "i32", "i32", "i1=false", "i1=false"]),
    "permlane64.i32": ("i32", ["i32"]),
    "set.inactive.i32": ("i32", ["i32", "i32"]),
    "wwm.i32": ("i32", ["i32"]),
    "strict.wwm.i32": ("i32", ["i32"]),
    "wqm.i32": ("i32", ["i32"]),
    "wavefrontsize": ("i32", []),
    "s.sleep": ("void", ["i32=1"]),
    "s.setprio": ("void", ["i16=1"]),
    "s.memtime": ("i64", []),
    "s.memrealtime": ("i64", []),
    "sched.barrier": ("void", ["i32=0"]),
    "sched.group.barrier": ("void", ["i32=8", "i32=1", "i32=0"]),
    "iglp.opt": ("void", ["i32=0"]),
    "wave.barrier": ("void", []),
    "s.barrier": ("void", []),
    "exp2.f32": ("float", ["float"]),
    "rcp.f32": ("float", ["float"]),
    "rsq.f32": ("float", ["float"]),
    "sqrt.f32": ("float", ["float"]),
    "log.f32": ("float", ["float"]),
    "sin.f32": ("float", ["float"]),
    "cos.f32": ("float", ["float"]),
    "fract.f32": ("float", ["float"]),
    "ldexp.f32": ("float", ["float", "i32"]),
    "frexp.mant.f32": ("float", ["float"]),
    "frexp.exp.i32.f32": ("i32", ["float"]),
    "fmed3.f32": ("float", ["float", "float", "float"]),
    "cvt.pkrtz": ("<2 x half>", ["float", "float"]),
    "perm": ("i32", ["i32", "i32", "i32"]),
    "ubfe.i32": ("i32", ["i32", "i32", "i32"]),
    "sbfe.i32": ("i32", ["i32", "i32", "i32"]),
    "alignbit": ("i32", ["i32", "i32", "i32"]),
    "class.f32": ("i1", ["float", "i32"]),
    "fma.legacy": ("float", ["float", "float", "float"]),
    "fmul.legacy": ("float", ["float", "float"]),
    "fdot2": ("float", ["<2 x half>", "<2 x half>", "float", "i1=false"]),
    "groupstaticsize": ("i32", []),
}

# Forms the generator cannot write (a pointer result): name -> snippet as is.
RAW = {
    "implicitarg.ptr": "local p = jitkc.intrinsic('llvm.amdgcn.implicitarg.ptr', 'ptr<i32,constant>') c:bitcast('ptr<i32,global>'):store(0, p:load(1, 'i32', 4))",
    "dispatch.ptr": "local p = jitkc.intrinsic('llvm.amdgcn.dispatch.ptr', 'ptr<i32,constant>') c:bitcast('ptr<i32,global>'):store(0, p:load(1, 'i32', 4))",
    "kernarg.segment.ptr": "local p = jitkc.intrinsic('llvm.amdgcn.kernarg.segment.ptr', 'ptr<i32,constant>') c:bitcast('ptr<i32,global>'):store(0, p:load(1, 'i32', 4))",
}


def jitkc_type(t):
    t = t.strip()
    if t in SCAL:
        return SCAL[t]
    m = re.fullmatch(r"<(\d+) x (\w+)>", t)
    if m and m.group(2) in SCAL:
        return "vec<%s,%s>" % (SCAL[m.group(2)], m.group(1))
    return None


def runtime(t):
    """A runtime value of LLVM type t (never a constant LLVM can fold)."""
    if t == "ptr1":
        return "c:bitcast('ptr<i8,global>')"
    if t == "ptr3":
        return "jitkc.lds('i8', 4096)"
    if t == "ptr8":
        return "jitkc.buffer(c, 4096)"
    bt = jitkc_type(t)
    if bt is None:
        raise ValueError(t)
    m = re.fullmatch(r"vec<(\w+),(\d+)>", bt)
    if m:
        return "jitkc.splat(%s, %s)" % (
            runtime({v: k for k, v in SCAL.items()}[m.group(1)]),
            m.group(2),
        )
    if bt == "i1":
        return "jitkc.thread_id(0):lt(7)"
    if bt in ("f16", "bf16", "f32", "f64"):
        return "jitkc.thread_id(0):cast('%s')" % bt
    return "jitkc.thread_id(0):cast('%s')" % bt if bt != "i32" else "jitkc.thread_id(0)"


def immediate(t, v):
    bt = jitkc_type(t)
    if bt == "i1":
        return "true" if v in ("true", "1") else "false"
    if bt == "i32":
        return str(int(v))
    return "jitkc.const('%s', %s)" % (bt, v)


def snippet(name, ret, args):
    full = "llvm.amdgcn." + name.split(":")[0]
    ops = []
    for a in args:
        if "=" in a:
            t, v = a.split("=", 1)
            ops.append(immediate(t, v))
        else:
            ops.append(runtime(a))
    if ret.startswith("{"):
        n = len(ret.strip("{}").split(","))
        call = "jitkc.intrinsic('%s', '%s'%s)" % (
            full,
            ret,
            "".join(", " + o for o in ops),
        )
        return "local r = %s c:bitcast('ptr<i32,global>'):store(0, r)" % call.replace(
            "'%s'" % ret, "'%s'" % ret
        )
    rt = "void" if ret == "void" else jitkc_type(ret)
    call = "jitkc.intrinsic('%s', '%s'%s)" % (full, rt, "".join(", " + o for o in ops))
    if rt == "void":
        return call
    if rt == "i1":
        return (
            "local r = %s c:bitcast('ptr<i32,global>'):store(0, jitkc.select(r, 1, 0))"
            % call
        )
    elem = re.fullmatch(r"vec<(\w+),\d+>", rt)
    return "local r = %s c:bitcast('ptr<%s,global>'):store(0, r)" % (
        call,
        elem.group(1) if elem else rt,
    )


def split_top(s):
    out, d, cur = [], 0, ""
    for ch in s:
        if ch in "(<{[":
            d += 1
        elif ch in ")>}]":
            d -= 1
        if ch == "," and d == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def corpus_forms(d):
    """name -> (ret, [operand spec]) from the first call of each intrinsic in the .ll files under d."""
    forms = {}
    pat = re.compile(
        r"call (?:[a-z_]+ )*(\S+(?: x \S+>)?|<\d+ x \w+>|void) @llvm\.amdgcn\.([\w.]+)\((.*)\)"
    )
    for root, _, files in os.walk(d):
        for f in sorted(files):
            if not f.endswith(".ll"):
                continue
            for line in open(os.path.join(root, f), errors="replace"):
                m = re.search(
                    r"call (void|<\d+ x \w+>|\{[^}]*\}|ptr addrspace\(\d+\)|\w+) @llvm\.amdgcn\.([\w.]+)\(",
                    line,
                )
                if not m or m.group(2) in forms:
                    continue
                start = m.end()
                depth, i = 1, start
                while i < len(line) and depth:
                    depth += line[i] == "("
                    depth -= line[i] == ")"
                    i += 1
                body = line[start : i - 1]
                ops, ok = [], True
                for a in split_top(body):
                    a = re.sub(
                        r"\b(noundef|immarg|signext|zeroext|nocapture|readonly|writeonly) ",
                        "",
                        a,
                    )
                    pm = re.match(r"ptr addrspace\((\d+)\)", a)
                    if pm:
                        ops.append("ptr" + pm.group(1))
                        continue
                    tm = re.match(r"(<\d+ x \w+>|\w+) (.+)$", a)
                    if not tm or jitkc_type(tm.group(1)) is None:
                        ok = False
                        break
                    t, v = tm.group(1), tm.group(2).strip()
                    if re.fullmatch(r"-?\d+|true|false", v):
                        ops.append("%s=%s" % (t, v))
                    else:
                        ops.append(t)
                ret = m.group(1)
                if (
                    not ok
                    or ret.startswith("{")
                    or (ret != "void" and jitkc_type(ret) is None)
                    or any(
                        o.startswith("ptr") and o not in ("ptr1", "ptr3", "ptr8")
                        for o in ops
                    )
                ):
                    continue
                forms[m.group(2)] = (ret, ops)
    return forms


def main():
    if len(sys.argv) < 2 or sys.argv[1] != "write":
        print(__doc__)
        return 2
    forms = dict(HAND)
    if "--corpus" in sys.argv:
        for k, v in corpus_forms(sys.argv[sys.argv.index("--corpus") + 1]).items():
            forms.setdefault(k, v)
    snippets = {k: snippet(k, *v) for k, v in forms.items()}
    snippets.update(RAW)
    probes = [{"name": k, "snippet": v} for k, v in sorted(snippets.items())]
    json.dump(probes, open(OUT, "w", newline="\n"), indent=1)
    print("%d probes -> %s" % (len(probes), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
