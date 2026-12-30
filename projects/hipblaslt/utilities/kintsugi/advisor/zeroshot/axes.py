# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Every key of TensileLite's ProblemType, classified, and the request forms that follow.

Each key of ``Problem._defaultProblemType`` (and each further config key ``ProblemType`` reads)
has one of four kinds.

- ``enumerated`` means its values are generated, probed and gated. ``domain`` takes them from
  the generator's validators and ``requests`` from what hipBLASLt's API can ask for.
- ``fixed`` means one value, with the reason it cannot vary.
- ``excluded`` means never requested, with the reason.
- ``delegated`` means owned by another stage report (MX), which registers its forms here.

Every reason names its evidence, a source file and a text that must (or must not) be in it.
A key the table does not classify raises ``Unclassified`` wherever the table is used.

A form is a set of non-base fields a request can carry on top of a typed-GEMM label
(``f16->f16/f32+OutputAmaxD``). ``forms`` lists them per label and layout, each key alone plus
the fields one request sets together, filtered by what the public API can reach. ``header``
is what TensileLite reads from a logic file header; the artifact gate compares every key of
it with the request's.
"""

from __future__ import annotations

import contextlib
import functools
import io
import itertools
from dataclasses import dataclass, field

KINDS = ("enumerated", "fixed", "excluded", "delegated")
# How the runtime matches a request's value r to a library's value v (the predicate named in
# the key's evidence). It is equal, v admits r when r is off, or r's bits are in v.
MATCHES = ("equal", "superset", "bitmask", "")
# Sources of evidence, relative to the hipBLASLt project directory.
SOURCES = {
    "problem": "tensilelite/tensilelite/SolutionStructs/Problem.py",
    "solution": "tensilelite/tensilelite/SolutionStructs/Solution.py",
    "contractions": "tensilelite/tensilelite/Contractions.py",
    "alpha": "tensilelite/tensilelite/Common/ScaleAlphaVec.py",
    "predicates": "tensilelite/include/Tensile/ContractionProblemPredicates.hpp",
    "host": "library/src/amd_detail/rocblaslt/src/tensile_host.cpp",
    "mat": "library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp",
    "mat_utils": "library/src/amd_detail/rocblaslt/src/include/rocblaslt_mat_utils.hpp",
    "utility": "library/src/amd_detail/rocblaslt/src/include/utility.hpp",
    "type_map": "library/src/amd_detail/rocblaslt/src/include/tensile_type_map.hpp",
    "types": "library/src/amd_detail/rocblaslt/include/rocblaslt-types.h",
}


class Unclassified(RuntimeError):
    """A ProblemType key without a classification, so nothing may be gated or enumerated."""


def _has(source, text):
    return (SOURCES[source], text, True)


def _lacks(source, text):
    return (SOURCES[source], text, False)


@dataclass(frozen=True)
class Axis:
    key: str
    kind: str
    group: str  # the request class the key belongs to
    reason: str
    evidence: tuple
    match: str = ""
    value: object = None  # for fixed, the one value (None if TensileLite derives it)
    pins: tuple = ()  # kernel parameters a kernel of a non-default value needs
    alternatives: tuple = ()  # ((asmCaps name, pins), ...), parameters that do instead
    owner: str = ""  # for delegated, the stage report that owns the key
    config: bool = False  # read by ProblemType from a config, not in _defaultProblemType


def _enumerated(key, group, match, reason, *evidence, pins=(), alternatives=(), config=False):
    return Axis(
        key,
        "enumerated",
        group,
        reason,
        evidence,
        match,
        pins=pins,
        alternatives=alternatives,
        config=config,
    )


def _fixed(key, value, reason, *evidence, config=False):
    return Axis(key, "fixed", "structure", reason, evidence, value=value, config=config)


def _excluded(key, group, reason, *evidence, config=False):
    return Axis(key, "excluded", group, reason, evidence, config=config)


def _mx(key):
    return Axis(
        key,
        "delegated",
        "mx",
        "an MX scale block field: enumerated, probed and gated by the MX stage report",
        (_has("host", "tensileProblem.setMXScaleFormat(hostMXScaleFormat(prob));"),),
        match="equal",
        owner="mx",
    )


_TYPES = (
    "the typed-GEMM table lists every (MAC A, MAC B, output, compute) tuple",
    _has("problem", "if gemmType not in _validGEMMTypes:"),
)
_OVERWRITTEN = (
    "initGEMM overwrites it from TransposeA/B and Batched",
    _has("problem", 'self["IndexAssignmentsA"] = [0, sumIdx] # N'),
)
_MIRROR = (
    "mirrors a summation index of a convolution contraction; a GEMM descriptor has none",
    _has("contractions", "bi = BoundIndex(aMirror=('MirrorDimsA' in d and i in d['MirrorDimsA']),"),
    _lacks("host", "MirrorDims"),
)
_CONST_STRIDE = (
    "generates no predicate; strides are asserted per solution",
    _has("problem", "# These no longer generate predicates - see AssertStrideEqualA/B below"),
)
_SPARSE = (
    "hipBLASLt never requests a sparse operand; the predicate is an equality on 0",
    _has("predicates", "return problem.sparse() == value;"),
    _lacks("host", "setSparse("),
)
_INT4 = (
    "int4 weights with group scales (W4A16): A is stored as int4 and dequantized to B's type",
    _has("host", "// A dequantizes to B's type before the MAC; both compute input types match B."),
    _has(
        "contractions", 'raise ValueError("ScaleBlockSizesA must be non-empty for int4 A (W4A16)")'
    ),
)

AXES = {
    axis.key: axis
    for axis in (
        _fixed(
            "OperationType",
            "GEMM",
            "TensileLite builds no other operation",
            _has(
                "problem",
                'raise Exception("Unsupported OperationType = %s" % self["OperationType"])',
            ),
        ),
        _enumerated("DataType", "types", "equal", *_TYPES),
        _enumerated(
            "DataTypeA",
            "conversion",
            "equal",
            "the storage type of A; hipBLASLt derives the MAC type from both storage types and "
            "the compute mode",
            _has("host", "roc2TensileComputeInputTypeA(const rocisa::DataType&       typeA,"),
            _has("contractions", 'ProblemPredicate("TypesEqual", value=(self.aType, self.bType,'),
        ),
        _enumerated(
            "DataTypeB",
            "conversion",
            "equal",
            "the storage type of B; hipBLASLt derives the MAC type from both storage types and "
            "the compute mode",
            _has("host", "roc2TensileComputeInputTypeB(const rocisa::DataType&       typeA,"),
            _has("contractions", 'ProblemPredicate("TypesEqual", value=(self.aType, self.bType,'),
        ),
        _enumerated("MacDataTypeA", "types", "equal", *_TYPES),
        _enumerated("MacDataTypeB", "types", "equal", *_TYPES),
        _enumerated(
            "DataTypeE",
            "aux",
            "equal",
            "the type of the aux output; hipBLASLt takes it from the request, D's type by default",
            _has("host", "this->aux_type = this->d_type;"),
            _has("predicates", "struct DataTypeEEqual"),
        ),
        _fixed(
            "DataTypeAmaxD",
            None,
            "always the compute type: no config sets it and hipBLASLt passes the compute type",
            _has("problem", 'self["DataTypeAmaxD"] = self["ComputeDataType"]'),
            _has("host", "tensileProblem.setAmaxD(compute_type, true);"),
        ),
        _enumerated("DestDataType", "types", "equal", *_TYPES),
        _enumerated("ComputeDataType", "types", "equal", *_TYPES),
        _enumerated(
            "F32XdlMathOp",
            "types",
            "equal",
            "fp32 with TF32 math, requested by the xf32 compute mode",
            _has("host", "tensileProblem.setF32XdlMathOp(rocisa::DataType::XFloat32);"),
            _has("predicates", "return problem.f32XdlMathOp() == value;"),
        ),
        _fixed(
            "UseBeta",
            True,
            "a library without beta only adds a BetaZero predicate, so it serves a subset of "
            "the requests the one with beta serves",
            _has("contractions", 'predicates.append(ProblemPredicate("BetaZero"))'),
        ),
        _enumerated(
            "UseE",
            "aux",
            "equal",
            "the aux output of the AUX epilogues and the E input of the activation gradients",
            _has("host", "tensileProblem.setUseE(true);"),
            _has("predicates", "return problem.useE() == value;"),
        ),
        _enumerated(
            "Gradient",
            "gradient",
            "equal",
            "the gradient epilogues (activation and bias gradients)",
            _has("host", "tensileProblem.setUseGradient(is_grad_enabled(prob.epilogue));"),
            _has("predicates", "return problem.useGradient() == value;"),
        ),
        _enumerated(
            "UseBias",
            "epilogue",
            "superset",
            "a bias vector; hipBLASLt requests it as a flag, so any nonzero library value "
            "serves it",
            _has("host", "tensileProblem.setUseBias(prob.bias != nullptr);"),
            _has("predicates", "return !problem.useBias() || value;"),
        ),
        _excluded(
            "UseGateResidual",
            "gate residual",
            "no hipBLASLt entry point requests a gate residual",
            _has("predicates", "return !problem.useGateResidual() || value;"),
            _lacks("host", "setUseGateResidual"),
            _lacks("mat", "GateResidual"),
        ),
        _enumerated(
            "BiasSrc",
            "gradient",
            "equal",
            "the operand a bias gradient is taken from (BGRADA, BGRADB); D otherwise",
            _has("host", "inline TensileLite::ContractionProblemGemm::TENSOR getBiasSrc("),
            _has("contractions", 'predicates.append(ProblemPredicate("BiasSrcWhiteList",'),
        ),
        _enumerated(
            "UseScaleAB",
            "scale",
            "superset",
            "scalar or vector scaling of A and B; a scaled library also admits an unscaled "
            "request",
            _has("host", 'tensileProblem.setUseScaleAB("Vector");'),
            _has(
                "predicates",
                "return problem.useScaleAB().empty() || (problem.useScaleAB() == value);",
            ),
        ),
        _enumerated("ScaleBlockSizesA", "int4", "superset", *_INT4),
        _enumerated(
            "ScaleZeroPointA",
            "int4",
            "equal",
            "per-group zero points of int4 weights",
            _has("contractions", 'ProblemPredicate("ScaleZeroPointA", value=self.scaleZeroPointA)'),
            _has("host", "isBlockScaleAZeroPoint(prob.scaleAType));"),
        ),
        _enumerated(
            "Int4EncodingA",
            "int4",
            "equal",
            "the encoding of int4 weights",
            _has("contractions", 'ProblemPredicate("Int4EncodingA", value=self.int4EncodingA)'),
            _has("host", "tensileProblem.setInt4EncodingA("),
        ),
        _enumerated(
            "UseScaleCD",
            "scale",
            "superset",
            "scaling of C and D",
            _has(
                "host",
                "tensileProblem.setUseScaleCD(prob.scaleC != nullptr || prob.scaleD != nullptr);",
            ),
            _has("predicates", "return !problem.useScaleCD() || value;"),
        ),
        _enumerated(
            "UseScaleAlphaVec",
            "epilogue",
            "bitmask",
            "an alpha vector along M (bit 0) or a device-scalar alpha (bit 2)",
            _has(
                "host",
                "tensileProblem.setUseScaleAlphaVec(prob.deviceScalarAlpha ? "
                "TensileLite::ScaleAlphaVecDeviceScalarBit",
            ),
            _has(
                "predicates",
                "return !problem.useScaleAlphaVec() || (problem.useScaleAlphaVec() & value);",
            ),
        ),
        _enumerated(
            "HighPrecisionAccumulate",
            "types",
            "equal",
            "set by the types: hipBLASLt accumulates in the compute type when it is wider "
            "than A's storage type",
            _has("host", "// HPA is active iff sizeof(compute type) > sizeof(input type)"),
            _has("predicates", "return problem.highPrecisionAccumulate() == value;"),
        ),
        _fixed(
            "SilentHighPrecisionAccumulate",
            False,
            "changes kernel names only",
            _has("problem", "# Keep kernel names the same for HPA mode.  Useful for testing."),
        ),
        _excluded("Sparse", "sparse", *_SPARSE),
        _enumerated(
            "ComplexConjugateA",
            "layout",
            "equal",
            "the conjugate transpose of a complex A",
            _has("host", "if(opA == HIPBLAS_OP_C)"),
        ),
        _enumerated(
            "ComplexConjugateB",
            "layout",
            "equal",
            "the conjugate transpose of a complex B",
            _has("host", "if(opB == HIPBLAS_OP_C)"),
        ),
        _fixed(
            "StochasticRounding",
            False,
            "the rounding of a converted input inside the kernel: no request predicate and no "
            "API setter, so a library of either value serves the same requests",
            _lacks("predicates", "tochasticRounding"),
            _lacks("host", "tochasticRounding"),
        ),
        _enumerated(
            "TransposeA",
            "layout",
            "equal",
            "the transpose of A",
            _has("host", "(opA != HIPBLAS_OP_N),"),
        ),
        _enumerated(
            "TransposeB",
            "layout",
            "equal",
            "the transpose of B",
            _has("host", "(opB != HIPBLAS_OP_N),"),
        ),
        _fixed(
            "Batched",
            True,
            "hipBLASLt always passes a batch dimension",
            _has("host", "{prob.m, prob.n, prob.batch_count},"),
        ),
        _fixed(
            "StridedBatched",
            True,
            "every hipBLASLt entry point selects kernels with strided batches",
            _has("mat", "bool strided_batch = true;"),
            _lacks("mat", "strided_batch = false"),
        ),
        _enumerated(
            "GroupedGemm",
            "grouped",
            "equal",
            "grouped GEMM",
            _has("host", "tensileProblem.setGroupedGemm(prob.grouped_gemm);"),
            _has("predicates", "return problem.groupedGemm() == value;"),
        ),
        _fixed("IndexAssignmentsA", None, *_OVERWRITTEN),
        _fixed("IndexAssignmentsB", None, *_OVERWRITTEN),
        _fixed(
            "NumIndicesC",
            None,
            "initGEMM overwrites it from Batched",
            _has("problem", 'self["NumIndicesC"] = 3'),
        ),
        _fixed(
            "UseInitialStridesAB",
            False,
            "hipBLASLt's operands have unit stride along their first index",
            _has("host", ", row_stride_a(1)"),
            _has("host", ", row_stride_b(1)"),
        ),
        _fixed(
            "UseInitialStridesCD",
            False,
            "hipBLASLt's outputs have unit stride along their first index",
            _has("host", ", row_stride_c(1)"),
            _has("host", ", row_stride_d(1)"),
        ),
        _fixed(
            "AllowNoFreeDims",
            False,
            "a GEMM has the two free indices M and N, so the relaxation never applies",
            _has("problem", '"AllowNoFreeDims": False,  # allow A or B to specify no free dims'),
        ),
        _fixed("SetConstStrideA", [], *_CONST_STRIDE),
        _fixed("SetConstStrideB", [], *_CONST_STRIDE),
        _fixed("SetConstStrideBias", [], *_CONST_STRIDE),
        _fixed("SetConstStrideGate", [], *_CONST_STRIDE),
        _fixed("MirrorDimsA", [], *_MIRROR),
        _fixed("MirrorDimsMXSA", [], *_MIRROR),
        _fixed("MirrorDimsB", [], *_MIRROR),
        _fixed("MirrorDimsMXSB", [], *_MIRROR),
        _fixed("MirrorDimsMetadata", [], *_MIRROR),
        _fixed(
            "NumIndicesLD",
            None,
            "initGEMM overwrites it",
            _has("problem", 'self["NumIndicesLD"] = 4'),
        ),
        _fixed(
            "IndexAssignmentsLD",
            None,
            "initGEMM overwrites it from NumIndicesC",
            _has("problem", 'self["IndexAssignmentsLD"][0] = self["NumIndicesC"] + 1'),
        ),
        _fixed(
            "TileAwareSelection",
            False,
            "no predicate and no API setter reads it",
            _lacks("contractions", "TileAwareSelection"),
            _lacks("host", "TileAwareSelection"),
        ),
        _enumerated(
            "Activation",
            "epilogue",
            "superset",
            "the fused activations; a library with them also admits a request without",
            _has("host", "tensileProblem.setActivationType(is_act_enabled(prob.epilogue)"),
            _has("predicates", "|| problem.activationType() == ActivationType::None)"),
        ),
        _fixed(
            "ActivationNoGuard",
            False,
            "hipBLASLt never requests an unguarded activation",
            _has("predicates", "return problem.activationNoGuard() == value;"),
            _lacks("host", "ctivationNoGuard"),
        ),
        _enumerated(
            "OutputAmaxD",
            "amax",
            "equal",
            "the absolute maximum of D as a second output",
            _has("host", "tensileProblem.setOutputAmaxD(prob.amaxD != nullptr);"),
            _has("predicates", "bool amaxDStatusEqual = (problem.outputAmaxD() == value);"),
            _has("solution", "OutputAmaxD requires GlobalSplitU=1"),
            pins=(("GlobalSplitU", 1), ("StreamK", 0)),
        ),
        _enumerated(
            "OutputPeerD",
            "peer",
            "equal",
            "a second D buffer for the partitions of a split GEMM",
            _has("host", "tensileProblem.setOutputPeerD(prob.dPeer != nullptr);"),
            _has("predicates", "return problem.outputPeerD() == value;"),
            _has("solution", '"OutputPeerD needs: " + ", ".join(unmet)'),
            pins=(("GlobalSplitU", 1), ("StreamK", 0)),
        ),
        _enumerated(
            "FusedA2A",
            "a2a",
            "equal",
            "a GEMM fused with an all-to-all exchange between devices",
            _has("host", "tensileProblem.setFusedA2A(toTensileFusedA2A(fusedInfo.mode));"),
            _has("predicates", "return problem.fusedA2A() == value;"),
            _has("solution", "requires GlobalSplitU=1 (the last work-group is elected"),
            pins=(("GlobalSplitU", 1), ("StreamK", 0)),
        ),
        _fixed(
            "SupportUserArgs",
            True,
            "a library without user arguments is refused for grouped requests and serves "
            "nothing the one with them does not",
            _has("predicates", "if(problem.getUseDeviceUserArguments() && problem.groupedGemm())"),
        ),
        _enumerated(
            "SwizzleTensorA",
            "swizzle",
            "equal",
            "A in a swizzled (tiled) order: read straight into registers, or loaded by "
            "TDM where the target has WMMA v3",
            _has("host", "tensileProblem.setSwizzleTensorA(prob.swizzleA);"),
            _has("predicates", "return problem.swizzleTensorA() == value;"),
            _has("solution", "A swizzled tensor is exempt: it never goes through LDS"),
            _has(
                "solution",
                'state["ProblemType"]["SwizzleTensorA"] and bool(state["TDMInst"] & 0x01)',
            ),
            pins=(("DirectToVgprA", True),),
            alternatives=(("HasWMMA_V3", (("TDMInst", 1),)),),
        ),
        _enumerated(
            "SwizzleTensorB",
            "swizzle",
            "equal",
            "B in a swizzled (tiled) order: read straight into registers, or loaded by "
            "TDM where the target has WMMA v3",
            _has("host", "tensileProblem.setSwizzleTensorB(prob.swizzleB);"),
            _has("predicates", "return problem.swizzleTensorB() == value;"),
            _has("solution", "A swizzled tensor is exempt: it never goes through LDS"),
            _has(
                "solution",
                'state["ProblemType"]["SwizzleTensorB"] and bool(state["TDMInst"] & 0x02)',
            ),
            pins=(("DirectToVgprB", True),),
            alternatives=(("HasWMMA_V3", (("TDMInst", 2),)),),
        ),
        _fixed(
            "isMixMode",
            None,
            "derived from the MAC types",
            _has("problem", 'self["isMixMode"] = True if not self["Sparse"]'),
        ),
        _excluded("MetadataLayout", "sparse", *_SPARSE),
        _mx("MXBlockA"),
        _mx("MXBlockB"),
        _mx("MXBlockFreeA"),
        _mx("MXBlockFreeB"),
        _mx("DataTypeMXSA"),
        _mx("DataTypeMXSB"),
        # Config keys ProblemType reads beside _defaultProblemType.
        _enumerated(
            "ActivationType",
            "epilogue",
            "superset",
            "the set of fused activations: hipBLASLt's own when Activation is set",
            _has("host", "? TensileLite::ActivationType::Hipblaslt_all"),
            _has("problem", "if typeStr not in ['all', 'hipblaslt_all']:"),
            config=True,
        ),
        _fixed(
            "ActivationComputeDataType",
            None,
            "hipBLASLt activates in the compute type, TensileLite's default",
            _has("host", "tensileProblem.setActivationComputeType(compute_type);"),
            _has("problem", 'self["ActivationComputeDataType"] = self["ComputeDataType"]'),
            config=True,
        ),
        _fixed(
            "BiasDataTypeList",
            None,
            "follows UseBias: TensileLite's default list for the types, or the list a "
            "required epilogue feature takes from shipped evidence. A library admits a request "
            "with a bias only if its list holds the request's bias types",
            _has("contractions", 'ProblemPredicate("BiasDataTypeWhiteList",'),
            _has("predicates", "if(value[i] == problem.bias().dataType())"),
            _has("problem", 'self["BiasDataTypeList"] = getBiasDataTypeListDefault(self)'),
            config=True,
        ),
        _excluded(
            "GateResidualDataTypeList",
            "gate residual",
            "no hipBLASLt entry point requests a gate residual",
            _lacks("host", "setUseGateResidual"),
            _has("problem", 'if "UseGateResidual" in config and config["UseGateResidual"]:'),
            config=True,
        ),
        _fixed(
            "FusedGemmA2A",
            None,
            "retired: TensileLite refuses the key",
            _has("problem", "ProblemType key FusedGemmA2A is retired; write FusedA2A: GemmA2A"),
            config=True,
        ),
    )
}

# --- the public API, as its sources state it ---------------------------------------------------
# Each table below is a copy; tests/test_axes.py parses the named source and compares.

# The storage types a request can name, from hipDataType_to_tensile_type (type_map).
API_STORAGE = (
    *("H", "S", "D", "B", "F8N", "B8N", "F8", "B8", "I8", "I", "C", "Z", "CH", "CBF"),
    *("F6", "B6", "F4", "I4"),
)
# The MAC types of each fast compute mode, from roc2TensileComputeInputTypeA/B (host).
API_FAST_COMPUTE = {
    "f16": ("H", "H"),
    "bf16": ("B", "B"),
    "f8_fnuz": ("F8N", "F8N"),
    "bf8_fnuz": ("B8N", "B8N"),
    "f8bf8_fnuz": ("F8N", "B8N"),
    "bf8f8_fnuz": ("B8N", "F8N"),
    "f8": ("F8", "F8"),
    "bf8": ("B8", "B8"),
    "f8bf8": ("F8", "B8"),
    "bf8f8": ("B8", "F8"),
}
# The 8-bit-or-narrower floats that are their own MAC type without a fast mode (host).
API_NARROW = ("F8", "B8", "F8N", "B8N", "F6", "B6", "F4")
# The values of UseScaleAB a request sets, from setTensileScaleAB (host).
API_SCALE_AB = ("", "Scalar", "Vector")
# What each epilogue requests, as (activation, bias, E, gradient, bias source), from
# is_act_enabled, is_bias_enabled, is_e_enabled, is_grad_enabled (utility) and getBiasSrc (host).
API_EPILOGUES = {
    "DEFAULT": (False, False, False, False, "D"),
    "RELU": (True, False, False, False, "D"),
    "BIAS": (False, True, False, False, "D"),
    "RELU_BIAS": (True, True, False, False, "D"),
    "GELU": (True, False, False, False, "D"),
    "GELU_BIAS": (True, True, False, False, "D"),
    "RELU_AUX": (True, False, True, False, "D"),
    "RELU_AUX_BIAS": (True, True, True, False, "D"),
    "GELU_AUX": (True, False, True, False, "D"),
    "GELU_AUX_BIAS": (True, True, True, False, "D"),
    "SIGMOID": (False, False, False, False, "D"),
    "DGELU": (True, False, True, True, "D"),
    "DGELU_BGRAD": (True, True, True, True, "D"),
    "BGRADA": (False, True, False, True, "A"),
    "BGRADB": (False, True, False, True, "B"),
    "DRELU": (True, False, True, True, "D"),
    "DRELU_BGRAD": (True, True, True, True, "D"),
    "SWISH_EXT": (True, False, False, False, "D"),
    "SWISH_BIAS_EXT": (True, True, False, False, "D"),
    "SWISH_AUX_EXT": (True, False, True, False, "D"),
    "SWISH_AUX_BIAS_EXT": (True, True, True, False, "D"),
    "CLAMP_EXT": (True, False, False, False, "D"),
    "CLAMP_BIAS_EXT": (True, True, False, False, "D"),
    "CLAMP_AUX_EXT": (True, False, True, False, "D"),
    "CLAMP_AUX_BIAS_EXT": (True, True, True, False, "D"),
}
# The operand op a swizzled operand needs, from validateMatmulSwizzleArgs (mat_utils).
API_SWIZZLE_OP = {"A": "T", "B": "N"}
SWIZZLE_EVIDENCE = (
    _has("mat_utils", "if(swizzleA && matmul_descr->op_A != HIPBLAS_OP_T)"),
    _has("mat_utils", "if(swizzleB && matmul_descr->op_B != HIPBLAS_OP_N)"),
)
# The compute modes that take A and B in one type only, from validateMatmulArgs (mat_utils).
API_COMPUTE_STORAGE = {"f32_fast_xf32": "S", "i32": "I8"}
API_COMPUTE_EVIDENCE = (
    _has("mat_utils", "&& compute_type == rocblaslt_compute_f32_fast_xf32)"),
    _has("mat_utils", "&& compute_type == rocblaslt_compute_i32)"),
)
# By validateW4A16Args and w4a16ScaleType (mat_utils), int4 weights need a group scale of B's
# type, which is fp16 or bf16.
API_INT4_B = ("H", "B")
API_INT4_EVIDENCE = (_has("mat_utils", "if(int4A && w4a16ScaleType(scaleAType) != typeB)"),)
# setUseScaleAlphaVec (host) requests no alpha vector, a vector along M or a device scalar.
API_ALPHA_REQUESTS = (0, 1, 4)
# The fused modes a request is mapped to, from toTensileFusedA2A (host).
API_FUSED_A2A = ("Disabled", "GemmA2A", "A2AGemm")
# W4A16 group sizes of one request (blockScaleAGroupSize, host), and the generator's check.
INT4_GROUPS = (32, 64, 128)
# The fields TensileLite needs beside a key, in its own words (problem).
IMPLIED_EVIDENCE = (
    _has("problem", "Use E is disabled cause Activation is set to False."),
    _has("problem", "Gradient is disabled cause bias and activation are both disabled."),
    _has("problem", "Use E is enabled cause Activation is enabled."),
    _has("problem", "BiasSrc is set to D cause Gradient is disabled."),
    _has("problem", "ActivationNoGuard is set to False cause Gradient is off."),
)
# Keys TensileLite reads only beside another one. Alone, a header's value changes nothing.
CONDITIONAL = {"UseE": "Activation", "BiasSrc": "Gradient", "ActivationNoGuard": "Gradient"}
# The groups of a base type, which are a label's own keys and not forms on top of it.
BASE_GROUPS = ("types", "layout")
# Keys a request sets only beside another field, so a form of one carries both.
BESIDE = {
    "DataTypeE": {"UseE": True},
    "BiasSrc": {"Gradient": True},
    "ActivationType": {"Activation": True},
}
# Keys whose forms are the storage types of a request (``conversions``), not single values.
STORAGE_KEYS = ("DataTypeA", "DataTypeB", "ScaleBlockSizesA", "ScaleZeroPointA", "Int4EncodingA")
# The value of a config key that ``_defaultProblemType`` does not hold when it is off.
OFF = {"ActivationType": "none"}
# Combinations of keys that one request does not set together are not listed by ``forms``;
# a job that names one in a label has it probed and built like a listed form.
COMBINATIONS = (
    "every value a request can carry of every enumerated key outside the base type is a "
    "form, alone on top of the type, plus the fields one request sets together (both "
    "scales, both operands' storage, both swizzled operands, an epilogue's fields with "
    "each aux type); any other combination is named by joining their tokens in a label"
)


@functools.lru_cache(maxsize=None)
def _generator():
    import importlib

    problem = importlib.import_module("tensilelite.SolutionStructs.Problem")
    alpha = importlib.import_module("tensilelite.Common.ScaleAlphaVec")
    datatype = importlib.import_module("tensilelite.Common.DataType")
    return problem, alpha, datatype.DataType


def classification():
    """``AXES`` once every key of TensileLite's ProblemType is in it; else ``Unclassified``."""
    problem, _, _ = _generator()
    defaults = set(problem._defaultProblemType)
    missing = sorted(defaults - set(AXES))
    stale = sorted(key for key, axis in AXES.items() if not axis.config and key not in defaults)
    if missing or stale:
        raise Unclassified(
            "ProblemType keys without a classification in zeroshot/axes.py: "
            f"{missing}; classified keys TensileLite no longer has: {stale}"
        )
    return AXES


def summary():
    """The classification as the coverage report carries it."""
    table = classification()
    out = {kind: {} for kind in KINDS}
    for key, axis in table.items():
        entry = {"group": axis.group, "reason": axis.reason}
        entry["evidence"] = [
            f"{path}: {'has' if present else 'has no'} {text!r}"
            for path, text, present in axis.evidence
        ]
        if axis.match:
            entry["match"] = axis.match
        if axis.owner:
            entry["owner"] = axis.owner
            entry["registered"] = axis.owner in OWNERS
        out[axis.kind][key] = entry
    return out


# --- value domains ---------------------------------------------------------------------------


def domain(key):
    """Every value of an enumerated key, from the generator's validators and tables."""
    problem, alpha, DataType = _generator()
    axis = classification()[key]
    if axis.kind != "enumerated":
        raise KeyError(f"{key} is {axis.kind}, not enumerated")
    default = problem._defaultProblemType.get(key)
    if key in ("DataType", "MacDataTypeA", "MacDataTypeB"):
        return tuple(dict.fromkeys(t for row in problem._validGEMMTypes for t in row[:2]))
    if key in ("DestDataType", "ComputeDataType"):
        index = 2 if key == "DestDataType" else 3
        return tuple(dict.fromkeys(row[index] for row in problem._validGEMMTypes))
    if key in _TYPE_KEYS:
        return API_STORAGE
    if key == "F32XdlMathOp":
        return ("S", "X")
    if key == "UseScaleAB":
        return API_SCALE_AB
    if key == "UseScaleAlphaVec":
        return tuple(alpha.VALID_SCALE_ALPHA_VEC_MODES)
    if key == "FusedA2A":
        return tuple(problem.FUSED_A2A_MODES)
    if key == "Int4EncodingA":
        return tuple(problem._INT4_ENCODING_CHAR)
    if key == "BiasSrc":
        return ("A", "B", "D")
    if key == "UseBias":
        return (0, 1, 2, 3)
    if key == "ScaleBlockSizesA":
        return ((),) + tuple(
            subset
            for size in range(1, len(INT4_GROUPS) + 1)
            for subset in itertools.combinations(INT4_GROUPS, size)
        )
    if key == "ActivationType":
        return ("none", "all", "hipblaslt_all")
    if isinstance(default, bool):
        return (False, True)
    raise Unclassified(f"enumerated key {key} has no value domain in zeroshot/axes.py")


def requests(key):
    """The values of an enumerated key a hipBLASLt request can carry (see ``API_*``)."""
    values = domain(key)
    if key == "UseBias":
        return (0, 1)
    if key == "UseScaleAlphaVec":
        return API_ALPHA_REQUESTS
    if key == "FusedA2A":
        return tuple(value for value in values if value in API_FUSED_A2A)
    if key == "ActivationType":
        return ("none", "hipblaslt_all")
    if key == "ScaleBlockSizesA":
        return ((),) + tuple((group,) for group in INT4_GROUPS)
    return values


def serves(key, library, request):
    """Whether a library whose ``key`` is ``library`` admits every request that one whose
    ``key`` is ``request`` admits (a request value is the least library value serving it)."""
    match = classification()[key].match
    if library == request:
        return True
    if key == "ScaleBlockSizesA":
        return bool(request) and set(request) <= set(library or ())
    if key == "ActivationType":
        return request == "none" or library == "all"
    if key == "UseScaleAB":
        return not request  # scalar and vector scaling are different kernels
    if match == "superset":
        return not request or bool(library)
    if match == "bitmask":
        return (request & library) == request
    return False


def library_values(key):
    """The library values worth building, the least one that admits each request value."""
    out = []
    for request in requests(key):
        values = domain(key)
        value = request if request in values else next(v for v in values if serves(key, v, request))
        if value not in out:
            out.append(value)
    return tuple(out)


# --- the public API's MAC types ----------------------------------------------------------------


def api_mac(storage_a, storage_b, mode=None):
    """``(MacA, MacB)`` hipBLASLt computes in, for two storage types and a fast compute mode
    (``API_FAST_COMPUTE``) or None, as roc2TensileComputeInputTypeA/B do."""
    _, _, DataType = _generator()
    if mode is not None:
        return API_FAST_COMPUTE[mode]
    mixed = {pair for pair in API_FAST_COMPUTE.values() if pair[0] != pair[1]}
    size = lambda t: DataType(t).numBytes()  # noqa: E731
    smaller = storage_a if size(storage_a) <= size(storage_b) else storage_b
    if storage_a == "I4":
        return storage_b, storage_b
    if (storage_a, storage_b) in mixed:
        return storage_a, storage_b
    return (
        storage_a if storage_a in API_NARROW else smaller,
        storage_b if storage_b in API_NARROW else smaller,
    )


def api_hpa(storage_a, compute):
    """HighPrecisionAccumulate as hipBLASLt sets it for A's storage type and a compute type."""
    _, _, DataType = _generator()
    return DataType(compute).numBytes() > DataType(storage_a).numBytes()


def _api_rule(store_a, store_b, compute, xdl):
    """Why hipBLASLt refuses a request of these storage types for the compute type, or ''."""
    mode = "f32_fast_xf32" if xdl else "i32" if compute == "I" else None
    only = API_COMPUTE_STORAGE.get(mode)
    if only and (store_a, store_b) != (only, only):
        return (
            f"compute mode {mode} takes A and B in {_type_token(only)} only " "(validateMatmulArgs)"
        )
    if store_a == "I4" and store_b not in API_INT4_B:
        names = " or ".join(_type_token(t) for t in API_INT4_B)
        return f"int4 weights need a group scale of B's type, {names} (validateW4A16Args)"
    return ""


def _api_pairs(mac_a, mac_b, compute, xdl=False):
    """``(reachable, refused)`` storage pairs of the MAC types, as ``{pair: how}`` and
    ``{pair: the rule that refuses it}``."""
    found = {}
    for pair in itertools.product(API_STORAGE, repeat=2):
        if api_mac(*pair) == (mac_a, mac_b):
            found[pair] = "the storage types' own MAC types (no fast compute mode)"
    if compute == "S" and not xdl:
        for mode, macs in API_FAST_COMPUTE.items():
            if macs == (mac_a, mac_b):
                for pair in itertools.product(API_STORAGE, repeat=2):
                    found.setdefault(pair, f"compute mode f32_fast_{mode}")
    refused = {pair: _api_rule(*pair, compute, xdl) for pair in found}
    return (
        {pair: how for pair, how in found.items() if not refused[pair]},
        {pair: why for pair, why in refused.items() if why},
    )


def api_storage(mac_a, mac_b, compute, xdl=False):
    """``{(storage A, storage B): how}`` of every storage pair of a request whose MAC types are
    ``(mac_a, mac_b)``; ``how`` names the compute mode or the default rule. With ``xdl`` the
    request computes fp32 with TF32 math."""
    return _api_pairs(mac_a, mac_b, compute, xdl)[0]


def api_refused(mac_a, mac_b, compute, xdl=False):
    """``{rule: count}`` of the storage pairs that map to the MAC types and that a rule of
    hipBLASLt's argument checks refuses."""
    out = {}
    for why in _api_pairs(mac_a, mac_b, compute, xdl)[1].values():
        out[why] = out.get(why, 0) + 1
    return out


# --- labels and forms ------------------------------------------------------------------------


@dataclass(frozen=True)
class Form:
    """Non-base fields of a request on top of a label."""

    name: str  # the label suffix, the tokens of ``fields`` joined by '+'
    cls: str  # the request class (the group of its keys)
    fields: dict = field(hash=False)  # the ProblemType fields it sets, implied ones included
    pins: dict = field(hash=False, default_factory=dict)  # kernel parameters it needs
    unreachable: str = ""  # why the public API cannot request it in this layout
    via: str = ""  # how the API reaches it, where that is not plain
    # ((asmCaps name, pins), ...), kernel parameters that serve it instead on such a target
    alternatives: tuple = field(hash=False, default=())


OWNERS = {}


def register_owner(name, forms):
    """Register the stage report that owns the ``delegated`` keys of ``name``.

    ``forms(label, layout)`` returns its ``Form`` list for a base label (with ``layout`` None,
    in any layout), each with the kernel parameters it needs as ``pins``. They join ``forms``,
    so they are probed, named by labels, built and gated like every other form. Until an
    owner registers, its keys are gated at TensileLite's defaults and a label that sets one
    is refused.

    Register at import of a module every process loads. A probe worker is handed the forms,
    but a later gate of a job resolves its labels again.
    """
    if not any(axis.owner == name for axis in AXES.values()):
        raise KeyError(f"no ProblemType key is delegated to {name!r}")
    OWNERS[name] = forms


def providers():
    """The registered owners as text. Rows of forms are valid only for the owners they were
    listed with, so every cache of them is keyed by this."""
    return (
        ",".join(
            f"{name}={getattr(forms, '__module__', '')}.{getattr(forms, '__qualname__', forms)}"
            for name, forms in sorted(OWNERS.items())
        )
        or "none"
    )


def _type_token(char):
    from . import coverage

    return coverage._type_name(char)


@functools.lru_cache(maxsize=None)
def _type_chars():
    _, _, DataType = _generator()
    return {_type_token(row["char"]): row["char"] for row in DataType.properties}


_TYPE_KEYS = ("DataTypeA", "DataTypeB", "DataTypeE")


def token(key, value):
    """The label token of one field, which is the key with its value unless it is a set flag."""
    if value is True:
        return key
    if key in _TYPE_KEYS:
        return f"{key}={_type_token(value)}"
    if isinstance(value, (list, tuple)):
        return f"{key}={'.'.join(str(item) for item in value)}"
    return f"{key}={value}"


def _parse(text):
    """``(key, value)`` of a label token; ValueError for one the classification refuses."""
    problem, _, _ = _generator()
    key, sep, raw = text.partition("=")
    axis = classification().get(key)
    if axis is None:
        raise ValueError(f"{key!r} is not a ProblemType key")
    if axis.kind == "delegated" and axis.owner not in OWNERS:
        raise ValueError(
            f"{key} is owned by the {axis.owner} stage report, which is not registered"
        )
    if axis.kind != "enumerated" and axis.kind != "delegated":
        raise ValueError(f"{key} is {axis.kind}: {axis.reason}")
    default = problem._defaultProblemType.get(key)
    if not sep:
        if not isinstance(default, bool):
            raise ValueError(f"{key} needs a value")
        return key, True
    if isinstance(default, bool):
        raise ValueError(f"{key} is a flag: name it without a value")
    try:
        if key in _TYPE_KEYS:
            value = _type_chars()[raw]
        elif isinstance(default, list):
            value = [int(item) for item in raw.split(".") if item]
        else:
            value = int(raw) if isinstance(default, int) else raw
    except (KeyError, ValueError):
        raise ValueError(f"{raw!r} is not a value of {key}") from None
    if axis.kind == "enumerated" and _hashable(value) not in domain(key):
        raise ValueError(f"{raw!r} is not a value of {key}: {list(domain(key))}")
    return key, value


def split(label):
    """``(base label, explicit fields)`` of a label; ValueError for a malformed one."""
    base, *tokens = label.split("+")
    fields = {}
    for text in tokens:
        key, value = _parse(text)
        if key in fields:
            raise ValueError(f"{key} is named twice in {label!r}")
        fields[key] = value
    return base, fields


def is_variant(label):
    return "+" in label


def name(fields):
    """The canonical label suffix of explicit ``fields`` (classification order)."""
    order = {key: index for index, key in enumerate(AXES)}
    return "+".join(token(key, fields[key]) for key in sorted(fields, key=order.__getitem__))


def join(base, fields):
    return f"{base}+{name(fields)}" if fields else base


def complete(key, fields):
    """Explicit ``fields`` with what TensileLite and hipBLASLt imply beside them, for a base
    label of type key ``(a, b, d, c[, X])``."""
    a, b, _, compute = key[:4]
    out = dict(fields)
    for side, mac in (("A", a), ("B", b)):
        if f"DataType{side}" in out:
            # Named, so TensileLite refuses a conversion it cannot do instead of changing the MAC.
            out[f"MacDataType{side}"] = mac
    if "DataTypeA" in out:
        out["HighPrecisionAccumulate"] = api_hpa(out["DataTypeA"], compute)
    if out.get("UseE"):
        out.setdefault("Activation", True)
    if out.get("Gradient") and not out.get("UseE"):
        out.setdefault("UseBias", 1)
    if out.get("Activation"):
        out.setdefault("ActivationType", "hipblaslt_all")
    return out


def _needing(fields):
    """The axes of the non-default ``fields`` that need kernel parameters."""
    problem, _, _ = _generator()
    for key, value in fields.items():
        axis = AXES.get(key)
        if axis and axis.pins and value != problem._defaultProblemType.get(key):
            yield axis


def pins(fields):
    """The kernel parameters the non-default ``fields`` need (the generator's own rules)."""
    out = {}
    for axis in _needing(fields):
        out.update(axis.pins)
    return out


def pin_alternatives(fields):
    """``((asmCaps name, pins), ...)`` with, for each capability, the parameters that serve
    ``fields`` with every key's alternative for it in place of the key's own pins."""
    out = []
    for capability in dict.fromkeys(c for axis in _needing(fields) for c, _ in axis.alternatives):
        merged = {}
        for axis in _needing(fields):
            swap = dict(axis.alternatives).get(capability)
            for name_, value in swap or axis.pins:
                # TDMInst is a mask of the operands, so two keys' bits add up.
                merged[name_] = merged.get(name_, 0) | value if name_ == "TDMInst" else value
        out.append((capability, merged))
    return tuple(out)


def pin_sets(form, capabilities):
    """The kernel parameters to try for ``form`` on a target with these assembler
    capabilities, its own first and then each alternative the target has."""
    return [form.pins] + [alt for name_, alt in form.alternatives if capabilities.get(name_)]


def _key(label):
    from . import coverage

    return coverage.candidates()[label]["key"]


ADOPTED = {}  # (label, layout) -> Form, resolved by the parent process of a job's worker


def adopt(label, layout, form):
    """Take ``form`` as what ``label`` names in ``layout``. A job's worker gets it from the
    parent, with the kernel parameters the probe found and without the owner that listed it."""
    ADOPTED[(label, layout)] = form


def fields(label):
    """The ProblemType fields of a label, its type's and then its form's."""
    from . import coverage

    adopted = next((form for (name_, _), form in ADOPTED.items() if name_ == label), None)
    if adopted is not None:
        return dict(coverage.candidates()[label.split("+", 1)[0]]["fields"], **adopted.fields)
    base, explicit = split(label)
    row = coverage.candidates()[base]
    return dict(row["fields"], **complete(row["key"], explicit))


def form_of(label, layout=None):
    """The ``Form`` a variant label names (reachability checked when ``layout`` is given)."""
    if (label, layout) in ADOPTED:
        return ADOPTED[(label, layout)]
    base, explicit = split(label)
    for owner in {AXES[key].owner for key in explicit if AXES[key].owner}:
        found = [form for form in OWNERS[owner](base, layout) if form.name == name(explicit)]
        if not found:
            raise ValueError(f"{label} is not a form of the {owner} stage report")
        return found[0]
    return _form(_key(base), explicit, layout)


def classes():
    """The request classes of the enumerated keys that are not part of a base type."""
    groups = [a.group for a in AXES.values() if a.kind in ("enumerated", "delegated")]
    return tuple(dict.fromkeys(group for group in groups if group not in BASE_GROUPS))


def _class(explicit):
    groups = list(dict.fromkeys(AXES[key].group for key in explicit))
    if "gradient" in groups:
        return "gradient"
    if "int4" in groups:
        return "int4"
    return "+".join(groups)


def _unreachable(full, layout):
    """Why no hipBLASLt request carries the fields ``full`` (in ``layout``, if given), or ''."""
    wanted = (bool(full.get("UseE")), bool(full.get("Gradient")), full.get("BiasSrc", "D"))
    if not any(
        (e, gradient, source) == wanted
        and (not activation or full.get("Activation"))
        and (not bias or full.get("UseBias"))
        for activation, bias, e, gradient, source in API_EPILOGUES.values()
    ):
        return (
            "no hipBLASLt epilogue requests "
            + ", ".join(f"{k}={v}" for k, v in zip(("UseE", "Gradient", "BiasSrc"), wanted))
            + " with these activation and bias fields (is_e_enabled, is_grad_enabled, getBiasSrc)"
        )
    if layout is None:
        return ""
    for side, (index, op) in zip("AB", enumerate(API_SWIZZLE_OP.values())):
        if full.get(f"SwizzleTensor{side}") and layout[index] != op:
            return (
                f"hipBLASLt accepts a swizzled {side} only with op {op} "
                f"(validateMatmulSwizzleArgs), not {layout[index]}"
            )
    return ""


def _form(key, explicit, layout=None, via=""):
    full = complete(key, explicit)
    return Form(
        name(explicit),
        _class(explicit),
        full,
        pins(full),
        _unreachable(full, layout),
        via,
        pin_alternatives(full),
    )


def epilogue_classes():
    """The (UseE, Gradient, BiasSrc) request classes of hipBLASLt's epilogues, each with the
    explicit fields of the library that serves it; the plain class is the base library."""
    out = {}
    for activation, bias, e, gradient, source in API_EPILOGUES.values():
        if not (e or gradient):
            continue
        explicit = {}
        if e:
            explicit["UseE"] = True
        if gradient:
            explicit["Gradient"] = True
        if source != "D":
            explicit["BiasSrc"] = source
        out.setdefault(name(explicit), explicit)
    return list(out.values())


def _conversions(key):
    """``(explicit fields, how the API reaches them)`` of every storage pair hipBLASLt maps
    to the MAC types of ``key`` other than the MAC types themselves, with one operand
    converted and with both."""
    a, b, _, compute = key[:4]
    out = []
    for (store_a, store_b), via in api_storage(a, b, compute, list(key[4:]) == ["X"]).items():
        if (store_a, store_b) == (a, b):
            continue
        explicit = {}
        if store_a != a:
            explicit["DataTypeA"] = store_a
        if store_b != b:
            explicit["DataTypeB"] = store_b
        if store_a != "I4":
            out.append((explicit, via))
            continue
        # A library with every group size serves each; zero points and encodings differ.
        for zero_point in (False, True):
            for index, encoding in enumerate(domain("Int4EncodingA")):
                extra = {"ScaleBlockSizesA": list(INT4_GROUPS)}
                if zero_point:
                    extra["ScaleZeroPointA"] = True
                if index:
                    extra["Int4EncodingA"] = encoding
                out.append((explicit | extra, via))
    return out


def conversions(label, layout=None):
    """Converted-input forms of ``label``, one for every storage pair the API maps to its MAC
    types, with one operand converted and with both."""
    key = _key(label)
    return [_form(key, explicit, layout, via) for explicit, via in _conversions(key)]


def _values(key, d):
    """The non-default values of an enumerated key that a request can carry on a type whose
    output type is ``d``."""
    problem, _, _ = _generator()
    off = (problem._defaultProblemType.get(key, OFF.get(key)), d if key == "DataTypeE" else None)
    return [value for value in library_values(key) if value not in off]


@functools.lru_cache(maxsize=None)
def _listed(label):
    """The forms of ``label`` in any layout, one per set of completed fields, in order."""
    key = _key(label)
    d = key[2]
    out = {}

    def add(explicit, via=""):
        form = _form(key, explicit, None, via)
        out.setdefault(repr(sorted(form.fields.items())), form)

    # Every enumerated key outside the base type, with each value a request can carry, alone.
    for key_, axis in classification().items():
        if axis.kind == "enumerated" and axis.group not in BASE_GROUPS and key_ not in STORAGE_KEYS:
            for value in _values(key_, d):
                add(BESIDE.get(key_, {}) | {key_: value})
    # The fields one request sets together, that is both scales, both swizzled operands, each
    # epilogue class in each aux type, and the storage types of both operands.
    for ab in _values("UseScaleAB", d):
        add({"UseScaleAB": ab, "UseScaleCD": True})
    add({"SwizzleTensorA": True, "SwizzleTensorB": True})
    for explicit in epilogue_classes():
        add(explicit)
        for aux in _values("DataTypeE", d) if explicit.get("UseE") else ():
            add(explicit | {"DataTypeE": aux})
    for explicit, via in _conversions(key):
        add(explicit, via)
    return tuple(out.values())


def forms(label, layout):
    """Every form of base ``label`` in ``layout`` (see ``COMBINATIONS``), the registered
    owners' forms included; ``unreachable`` says why the API cannot request one there."""
    from dataclasses import replace

    out = [replace(form, unreachable=_unreachable(form.fields, layout)) for form in _listed(label)]
    for owner in OWNERS.values():
        out += list(owner(label, layout))
    return out


# --- what TensileLite reads ------------------------------------------------------------------


def _plain(value):
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return _plain(getattr(value, "value", str(value)))


def state(config, header=False):
    """The state TensileLite's ``ProblemType`` derives from ``config``, as a logic header
    stores it. ``config`` is a request's fields, or with ``header`` a logic header read as the
    loader reads it. Raises ValueError with TensileLite's words when it refuses."""
    from copy import deepcopy

    from tensilelite.LibraryIO import normalizeLogicProblemType

    from ..corpus import _GENERATOR_LOCK

    problem, _, _ = _generator()
    classification()
    config = deepcopy(dict(config))
    with _GENERATOR_LOCK, contextlib.redirect_stdout(io.StringIO()):
        try:
            if header:
                normalizeLogicProblemType(config)
            built = problem.ProblemType(config, False)
        except (Exception, SystemExit) as error:  # noqa: BLE001 - TensileLite's own refusal
            raise ValueError(f"TensileLite refused the problem type: {error}"[:300]) from None
        return {key: _plain(value) for key, value in built.state.items()}


def same_class(one, other):
    """Whether two states serve the same requests where the runtime needs equality."""
    return all(
        one.get(key) == other.get(key) for key, axis in AXES.items() if axis.match == "equal"
    )


def epilogue(request, wanted):
    """The part of the default epilogue ``wanted`` a form's ``request`` can carry, each field
    (an activation with its type) TensileLite accepts without moving the request to another
    equality class, such as a bias gradient that an activation would turn into an activation
    gradient."""
    plain, kept = state(request), {}
    wanted = {key: value for key, value in wanted.items() if key not in request}  # the form's own
    groups = [[k for k in wanted if k.startswith("Activation")]]
    groups += [[k] for k in wanted if not k.startswith("Activation")]
    for group in filter(None, groups):
        trial = {**kept, **{key: wanted[key] for key in group}}
        with contextlib.suppress(ValueError):
            if same_class(state({**request, **trial}), plain):
                kept = trial
    return kept


def admits(library, request):
    """Whether a library of state ``library`` admits a request of state ``request``, with every
    key equal or served under its match rule."""
    for key in sorted(set(library) | set(request)):
        have, want = library.get(key), request.get(key)
        if have == want or key in DERIVED_FROM_SUPERSET:
            continue
        if key == "BiasDataTypeList":
            # The runtime looks the request's bias type up in the library's list.
            if request.get("UseBias") and not set(want or ()) <= set(have or ()):
                return False
            continue
        axis = AXES.get(key)
        if axis is None or axis.match not in ("superset", "bitmask"):
            return False
        if not serves(key, _hashable(have), _hashable(want)):
            return False
    return True


# State keys ProblemType derives from the superset keys alone. They follow and never decide.
DERIVED_FROM_SUPERSET = ("BetaOnlyUseBias",)


def _hashable(value):
    return tuple(value) if isinstance(value, list) else value


def header_problem(label, layout, header, attached=None):
    """None if TensileLite reads ``header`` as the problem type of (label, layout), else why.

    Every key of the state is compared. The header is the request's own, or the request with
    the default epilogue where that keeps the equality classes; with the validated fields
    ``attached`` of required epilogue features it is the request with exactly those.
    """
    from . import oracle

    try:
        request = oracle.problem_type(label, layout, False)
    except (KeyError, ValueError) as error:
        return f"unknown problem type {label}: {error}"[:300]
    try:
        actual = state(header, header=True)
        allowed = [state(dict(request, **(attached or {})))]
    except ValueError as error:
        return str(error)
    if not attached:
        with contextlib.suppress(ValueError):
            allowed.append(state(oracle.problem_type(label, layout, True)))

    def wrong(expected):
        return [key for key in set(expected) | set(actual) if actual.get(key) != expected.get(key)]

    expected = min(allowed, key=lambda candidate: len(wrong(candidate)))
    keys = sorted(wrong(expected), key=lambda k: (k not in AXES or AXES[k].kind == "fixed", k))
    if not keys:
        return None
    shown = {key: actual.get(key) for key in keys[:6]}
    return f"{shown}, expected {{{', '.join(f'{k!r}: {expected.get(k)!r}' for k in shown)}}}" + (
        f" (and {len(keys) - 6} more keys)" if len(keys) > 6 else ""
    )
