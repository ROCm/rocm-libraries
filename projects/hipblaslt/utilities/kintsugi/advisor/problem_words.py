# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The names a request uses for a problem type, independent of generator availability.

Three catalogs are covered, each pinned to its source by a test. They are the keys of
TensileLite's ``Problem._defaultProblemType`` (``ALIASES``), the options of hipblaslt-bench
(``BENCH_FIELDS`` and ``BENCH_UNUSED``) and the enumerators of ``hipblaslt.h`` (``API``). These
are names, not a list of supported combinations.
"""

import re

# Spellings of each ProblemType key beside the key itself. An empty alias still recognizes it.
ALIASES = {
    "OperationType": r"tensor[ _-]?contraction|convolution\w*",
    "DataType": "",
    "DataTypeA": "",
    "DataTypeB": "",
    "MacDataTypeA": r"compute[ _-]?input[ _-]?type[ _-]?a|converted[ -]inputs?|input conversion",
    "MacDataTypeB": r"compute[ _-]?input[ _-]?type[ _-]?b",
    "DataTypeE": r"aux[ _-]?type",
    "DataTypeAmaxD": r"amax[ _-]?d[ _-]?type",
    "DestDataType": "",
    "ComputeDataType": "",
    "F32XdlMathOp": r"xdl[ _-]?math|tf32x[13]",
    "UseBeta": r"beta|betai",
    "UseE": r"aux(?:iliary)?(?:[ _-]+(?:input|output))?",
    "Gradient": r"gradients?|backward|bgrad[ab]?|dgrad|wgrad|grad|dgelu|drelu",
    "UseBias": r"bias(?:es)?(?:[ _-]+vector)?|bias[ _-]?type",
    "UseGateResidual": r"gate[ _-]?residual",
    "BiasSrc": r"bias[ _-]?source",
    "UseScaleAB": (
        r"scale[ _-]?a(?:[ _/-]*(?:and[ _-]*)?b)?|scale[ _-]?b|"
        r"scal(?:e[sd]?|ing)\s+(?:for\s+)?(?:a|b)(?:\s*(?:/|and|&)\s*b)?|"
        r"(?:a\s*(?:/|and|&)\s*b|a|b|per[- ]tensor|scalar|vector)[ -]+scal(?:es?|ing)(?!_)|scaled"
    ),
    "ScaleBlockSizesA": r"w4a16|group[ -]?scal\w*",
    "ScaleZeroPointA": r"zero[ _-]?points?",
    "Int4EncodingA": r"int4[ _-]?encoding|a_int4_encoding",
    "UseScaleCD": (
        r"scale[ _-]?c(?:[ _/-]*(?:and[ _-]*)?d)?|scale[ _-]+d|"
        r"scal(?:e|ing)\s+a/b/c/d|"
        r"scal(?:e[sd]?|ing)\s+(?:for\s+)?(?:c|d)(?:\s*(?:/|and|&)\s*d)?|"
        r"(?:c\s*(?:/|and|&)\s*d|c|d)[ -]+scal\w*"
    ),
    "UseScaleAlphaVec": (
        r"(?:scale[ _-]*)?alpha[ _-]*vec(?:tor)?|per[- ](?:channel|row|column)\s+alpha|vector\s+alpha"
    ),
    "HighPrecisionAccumulate": r"hpa|high[ -]precision accumulat\w*",
    "SilentHighPrecisionAccumulate": r"silent[ _-]?hpa",
    "Sparse": r"sparsity|structured[ -]sparse",
    "ComplexConjugateA": (
        r"conjugat\w*(?:\s+transpose)?(?:\s+(?:of\s+)?a)?(?!\s+(?:of\s+)?b(?![a-z0-9]))"
    ),
    "ComplexConjugateB": r"conjugat\w*(?:\s+transpose)?\s+(?:of\s+)?b",
    "StochasticRounding": r"stochastic[ _-]rounding",
    "TransposeA": r"transa",
    "TransposeB": r"transb",
    "Batched": r"batch(?:ed|ing)|batch[ _-]mode",
    "StridedBatched": "",
    "GroupedGemm": r"grouped(?:[ _-]?(?:gemms?|matmul))?|hipblasltgroupedmatrixlayoutcreate",
    "IndexAssignmentsA": "",
    "IndexAssignmentsB": "",
    "NumIndicesC": "",
    "UseInitialStridesAB": r"initial[ _-]?strides?[ _-]?ab",
    "UseInitialStridesCD": r"initial[ _-]?strides?[ _-]?cd",
    "AllowNoFreeDims": r"no free dim\w*",
    "SetConstStrideA": r"stride[ _-]?a|lda",
    "SetConstStrideB": r"stride[ _-]?b|ldb",
    "SetConstStrideBias": r"bias[ _-]?stride",
    "SetConstStrideGate": r"gate[ _-]?stride",
    "MirrorDimsA": "",
    "MirrorDimsMXSA": "",
    "MirrorDimsB": "",
    "MirrorDimsMXSB": "",
    "MirrorDimsMetadata": "",
    "NumIndicesLD": "",
    "IndexAssignmentsLD": r"stride[ _-][cde]|ld[cde]|leading dimensions?",
    "TileAwareSelection": r"tile[ -]aware",
    "Activation": r"activations?|d?relu|d?gelu|silu|swish|sigmoid|tanh|clamp",
    "ActivationNoGuard": "",
    "OutputAmaxD": r"amax(?:[ _-]*(?:of\s+)?d)?|abs(?:olute)?[ _-]?max(?:imum)? of d",
    "OutputPeerD": r"peer[ _-]?d",
    "FusedA2A": r"a2a|all[ -]to[ -]all",
    "SupportUserArgs": r"(?:device[ _-]*)?user[ _-]?arg(?:ument)?s?",
    "SwizzleTensorA": r"swizzl(?:ed?|ing)[ _-]*(?:(?:input|tensor)[ _-]?)?a|a swizzled",
    "SwizzleTensorB": r"swizzl(?:ed?|ing)[ _-]*(?:(?:input|tensor)[ _-]?)?b|b swizzled",
    "isMixMode": r"mix[ _-]?mode",
    "MetadataLayout": "",
    "MXBlockA": r"mx[ _-]?block[ _-]?a",
    "MXBlockB": r"mx[ _-]?block[ _-]?b",
    "MXBlockFreeA": "",
    "MXBlockFreeB": "",
    "DataTypeMXSA": r"mx[ _-]?scale[ _-]?type[ _-]?a|mxsa",
    "DataTypeMXSB": r"mx[ _-]?scale[ _-]?type[ _-]?b|mxsb",
}

# A word that names one value of a key states that value, not merely the key.
VALUES = {
    "FusedA2A": {
        "GemmA2A": r"gemm[ _-]?a2a",
        "A2AGemm": r"a2a[ _-]?gemm",
        "GemmRS": r"gemm[ _-]?rs",
    },
    "Int4EncodingA": {"UnsignedBias8": r"unsigned[ _-]?bias[ _-]?8"},
    "Sparse": {"1": r"sparse[ _-]?a", "2": r"sparse[ _-]?b"},
    "StridedBatched": {
        "True": r"strided[ _-]batch\w*",
        "False": r"pointer[ _-]array|general[ _-]batch\w*",
    },
}

# Read through a_type, b_type, d_type and compute_type. A bare mention carries no value.
TYPE_KEYS = {
    "DataType": "a_type",
    "DataTypeA": "a_type",
    "DataTypeB": "b_type",
    "DestDataType": "d_type",
    "ComputeDataType": "compute_type",
}

# The same flag names are used by the MCP and the prose parser.
SPEC_FLAGS = {
    "bias": "UseBias",
    "gradient": "Gradient",
    "activation": "Activation",
    "aux": "UseE",
    "scale_ab": "UseScaleAB",
    "scale_alpha_vector": "UseScaleAlphaVec",
}
PROBLEM_FLAGS = {
    "grouped_gemm": "GroupedGemm",
    "amax_d": "OutputAmaxD",
    "scale_cd": "UseScaleCD",
    "swizzle_a": "SwizzleTensorA",
    "swizzle_b": "SwizzleTensorB",
}
LAYOUT_FLAGS = {"trans_a": "TransposeA", "trans_b": "TransposeB"}
MX_PARAMS = {
    f"mx_{name}_{side.lower()}": key + side
    for side in "AB"
    for name, key in (
        ("block", "MXBlock"),
        ("block_free", "MXBlockFree"),
        ("scale_type", "DataTypeMXS"),
    )
}
# The request flag that states a key when the key is given as true or false.
KEY_FLAGS = {key: name for name, key in {**SPEC_FLAGS, **PROBLEM_FLAGS, **LAYOUT_FLAGS}.items()}


def _spellings(key, aliases):
    # Avoid interpreting "all data types" as a DataType assignment.
    parts = re.split(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", key)
    name = (r"[_-]*" if key == "DataType" else r"[ _-]*").join(parts).lower()
    return name + ("|" + aliases if aliases else "")


WORDS = {key: _spellings(key, aliases) for key, aliases in ALIASES.items()}

_RUN = "it is a hipblaslt-bench run setting, and a library build runs no benchmark"
_CALL = "it is an argument of each call, and the build selects no kernel by it"
_SOLUTION = "it picks among the kernels of an installed library at run time"
# hipblaslt-bench options (clients/bench/src/client.cpp) that name a request field or a
# ProblemType key and spell its value the same way.
BENCH_FIELDS = {
    **dict.fromkeys(("sizem", "sizen", "sizek"), "problems"),
    **{name: name for name in ("a_type", "b_type", "d_type", "compute_type")},
    "compute_input_typeA": "MacDataTypeA",
    "compute_input_typeB": "MacDataTypeB",
    "transA": "trans_a",
    "transB": "trans_b",
    "swizzleA": "swizzle_a",
    "swizzleB": "swizzle_b",
    "batch_count": "batch",
    "activation_type": "activation_type",
    "bias_source": "bias_source",
    "bias_vector": "bias",
    "scaleA": "scale_ab",
    "scaleB": "scale_ab",
    "int4_encoding": "Int4EncodingA",
    "scaleC": "scale_cd",
    "scaleD": "scale_cd",
    "scaleAlpha_vector": "scale_alpha_vector",
    "amaxD": "amax_d",
    "use_e": "aux",
    "aux_type": "DataTypeE",
    "gradient": "gradient",
    "grouped_gemm": "grouped_gemm",
    "use_user_args": "SupportUserArgs",
}
# The other options, each with the reason a library build has no use for it.
BENCH_UNUSED = {
    **dict.fromkeys(
        (
            *("lda", "ldb", "ldc", "ldd", "lde", "any_stride"),
            *(f"stride_{side}" for side in "abcde"),
            *("alpha", "alphai", "beta", "betai", "activation_arg1", "activation_arg2"),
            *("bias_stride", "c_equal_d", "workspace", "HMM", "sm_count_target"),
            *("streamk_tile_scheduling", "hybrid_assignment_policy", "uniform_summation_order"),
            *("fast_accum", "partitions", "split_dim"),
            *(f"part_place_{side}" for side in "abcd"),
        ),
        _CALL,
    ),
    **dict.fromkeys(
        (
            *("function", "initialization", "verify", "verify_strict", "post_bench_verify_iters"),
            *("ulp", "uniform_check", "iters", "cold_iters", "adaptive", "adaptive_warmup_time"),
            *("adaptive_sample_time", "adaptive_measure_time", "adaptive_max_measure_time"),
            *("adaptive_min_iters", "adaptive_max_iters", "adaptive_noise_threshold"),
            *("adaptive_stability_threshold", "adaptive_stability_window"),
            *("adaptive_stability_interval", "device", "log_function_name", "function_filter"),
            *("api_method", "print_kernel_info", "output_json", "rotating", "use_gpu_timer"),
            *("skip_slow_solution_ratio", "flush", "icache_rotate", "dump_matrix"),
            *("cotenant-cus", "cotenant-max-occupancy", "help", "version"),
        ),
        _RUN,
    ),
    **dict.fromkeys(
        ("algo_method", "solution_index", "solution_uid", "requested_solution"), _SOLUTION
    ),
    **dict.fromkeys(("splitk", "wgm"), "it overrides a parameter of a selected kernel at run time"),
    "precision": "it sets several types at once. Give a_type, b_type and d_type",
    "c_type": "a problem type names the A, B and D types and the compute type, not a C type",
    "scale_type": "no ProblemType field holds the type of the alpha and beta scalars",
    "batch_mode": "it is a number. State StridedBatched as true or false",
    "bias_type": "the bias type is the required_settings epilogue feature BiasDataTypeList",
    "device_scalar_alpha": "no request field states it. Give UseScaleAlphaVec as 5, 6 or 7",
    **dict.fromkeys(
        ("amaxScaleA", "amaxScaleB"),
        "the bench derives a scale value from the data. Give scale_ab for the kernel feature",
    ),
}

_ACTIVATIONS = {"RELU": "relu", "GELU": "gelu", "SWISH": "swish", "CLAMP": "clamp"}


def _epilogue(name):
    """The request fields of a ``hipblasLtEpilogue_t`` name, from its words."""
    fields = {}
    for word in name.removesuffix("_EXT").split("_"):
        kind = _ACTIVATIONS.get(word.removeprefix("D"))
        if kind:
            fields.update(activation=True, activation_type=kind)
            if word.startswith("D"):
                fields.update(gradient=True, aux=True)
        elif word == "BIAS":
            fields["bias"] = True
        elif word == "AUX":
            fields["aux"] = True
        elif word.startswith("BGRAD"):
            fields.update(gradient=True, bias=True)
            if word != "BGRAD":
                fields["bias_source"] = word[-1].lower()
        elif word != "DEFAULT":
            raise KeyError(name)
    return fields


_VALUE = "it names an attribute, not its value. Give {}"
_ORDER = "the memory order of a matrix belongs to its layout in each call"
# The enumerators of hipblaslt.h without the HIPBLASLT_ prefix, each with the request fields it
# states or the reason no field states it. The first pattern that matches a whole name decides.
API = (
    (r"EPILOGUE_SIGMOID", "the library enables no activation for it (is_act_enabled)"),
    (r"EPILOGUE_\w+", _epilogue),
    (r"BATCH_MODE_STRIDED", {"StridedBatched": True}),
    (r"BATCH_MODE_POINTER_ARRAY", {"StridedBatched": False}),
    (r"BATCH_MODE_GROUPED|GROUPED_MATRIX_LAYOUT_\w+", {"grouped_gemm": True}),
    (r"MATMUL_DESC_AMAX_D_POINTER", {"amax_d": True}),
    (r"MATMUL_DESC_BIAS_POINTER", {"bias": True}),
    (r"MATMUL_DESC_[AB]_SCALE_POINTER", {"scale_ab": True}),
    (r"MATMUL_DESC_[CD]_SCALE_POINTER", {"scale_cd": True}),
    (r"MATMUL_DESC_EPILOGUE_AUX_POINTER", {"aux": True}),
    (r"INT4_ENCODING_SIGNED_EXT", {"Int4EncodingA": "Signed"}),
    (r"INT4_ENCODING_UNSIGNED_BIAS8_EXT", {"Int4EncodingA": "UnsignedBias8"}),
    (r"POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST", {"scale_alpha_vector": True}),
    (r"MATMUL_MATRIX_SCALE_SCALAR_32F", {"scale_ab": True, "scale_ab_mode": "Scalar"}),
    (r"MATMUL_MATRIX_SCALE_OUTER_VEC_32F", {"scale_ab": True, "scale_ab_mode": "Vector"}),
    (r"ORDER_COL", {}),
    (
        r"MATMUL_MATRIX_SCALE_BLK128X128_32F",
        "it is an FP32 scale for each 128x128 block. hipblaslt.h marks it as not supported yet, "
        "and no ProblemType field states it",
    ),
    (
        r"MATMUL_MATRIX_SCALE_(?:VEC|BLK)\d+_(?:UE\dM\d|32F)\w*",
        "it is an MX or block scale mode. Give mx_block_a and mx_scale_type_a (or the _b fields)",
    ),
    (
        r"MATMUL_MATRIX_SCALE_VEC\d+_16B?F(?:_ZP)?_EXT",
        "it is a group scale of int4 weights. Give ScaleBlockSizesA",
    ),
    (r"ORDER_\w+|MATRIX_LAYOUT_ORDER", _ORDER),
    (r"POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT", BENCH_UNUSED["device_scalar_alpha"]),
    (r"POINTER_MODE_(?:HOST|DEVICE)", _CALL),
    (r"MATRIX_LAYOUT_BATCH_COUNT", _VALUE.format("batch")),
    (r"MATRIX_LAYOUT_TYPE", _VALUE.format("a_type, b_type or d_type")),
    (r"MATRIX_LAYOUT_BATCH_MODE", _VALUE.format("StridedBatched or grouped_gemm")),
    (r"MATRIX_LAYOUT_(?:ROWS|COLS|LD|OFFSET|STRIDED_BATCH_OFFSET)", _CALL),
    (r"MATMUL_DESC_TRANS[AB]", _VALUE.format("trans_a or trans_b")),
    (r"MATMUL_DESC_EPILOGUE", _VALUE.format("the HIPBLASLT_EPILOGUE_ name")),
    (r"MATMUL_DESC_BIAS_DATA_TYPE", BENCH_UNUSED["bias_type"]),
    (r"MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER", "no kernel applies a scale to the aux output"),
    (r"MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE", _VALUE.format("DataTypeE")),
    (r"MATMUL_DESC_POINTER_MODE", _VALUE.format("the HIPBLASLT_POINTER_MODE_ name")),
    (r"MATMUL_DESC_[AB]_SCALE_MODE", _VALUE.format("the HIPBLASLT_MATMUL_MATRIX_SCALE_ name")),
    (r"MATMUL_DESC_COMPUTE_INPUT_TYPE_[AB]_EXT", _VALUE.format("MacDataTypeA or MacDataTypeB")),
    (r"MATMUL_DESC_A_INT4_ENCODING_EXT", _VALUE.format("Int4EncodingA")),
    (
        r"MATMUL_DESC_(?:EPILOGUE_AUX_LD|EPILOGUE_AUX_BATCH_STRIDE|BIAS_BATCH_STRIDE|"
        r"ALPHA_BATCH_STRIDE|BETA_BATCH_STRIDE|EPILOGUE_ACT_ARG[01]_EXT|SM_COUNT_TARGET|"
        r"STREAMK_TILE_SCHEDULING_EXT|UNIFORM_SUMMATION_ORDER_EXT|FAST_ACCUM|"
        r"EMULATION_DESCRIPTOR)",
        _CALL,
    ),
    (r"MATMUL_DESC_(?:MAX|EXPERIMENTAL_RESERVED)", "it is not an attribute"),
    (
        r"MATMUL_DESC_[AB]_SCALE_POINTER_VEC_EXT",
        "hipblaslt.h deprecates it. Name HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F",
    ),
    (r"MATMUL_MATRIX_SCALE_END|INT4_ENCODING_END_EXT", "it marks the end of an enumeration"),
    (r"MATMUL_PREF_\w+|STREAMK_TILE_SCHEDULING_\w+|INTEGER_WIDTH_\w+|EMULATION_DESC_\w+", _CALL),
    (r"MATRIX_TRANSFORM_DESC_\w+", "it belongs to the matrix transform, not to a GEMM"),
)


def api(name):
    """The request fields a ``HIPBLASLT_`` enumerator states, or the reason none does.

    ``None`` for a name no pattern of ``API`` covers.
    """
    short = name.upper().removeprefix("HIPBLASLT_")
    for pattern, meaning in API:
        if re.fullmatch(pattern, short):
            try:
                return meaning(short.split("_", 1)[1]) if callable(meaning) else meaning
            except KeyError:
                return None
    return None


def unused(name):
    """Why a zero-shot build has no use for a bench option or an API name, if it has none."""
    meaning = api(name) if name.upper().startswith("HIPBLASLT_") else BENCH_UNUSED.get(name)
    return meaning if isinstance(meaning, str) else None


MX = (
    r"mx(?:(?:bf|[bf]p?)?\d+|scale\w*|block\w*)?|microscal\w*|block[ -]scal\w*|"
    r"b(?:16|32|128)u?e(?:8(?:m0)?|5m3|4m3)|u?e(?:8(?:m0)?|5m3)|ue4m3"
)


def scale_code(value):
    code = value.upper().removeprefix("U")
    return {"E4M3": "F8", "E8M0": "E8"}.get(code, code)


def _size(word):
    """A block size. A word that is no whole number stays as written and matches no library."""
    word = word.rstrip(".")
    return int(word) if word.isdecimal() else word


def mx_fields(low, enabled):
    """Read MX separately from the storage types, including a shared block or scale type."""
    extra = {}
    if enabled is not None:
        extra["mx"] = enabled
    if re.search(r"mx[ _-]*scale[ _-]*format", low):
        extra["MXScaleFormat"] = True
    for name, key in MX_PARAMS.items():
        prefix = rf"(?<![a-z0-9])(?:{WORDS[key]})\s*(?:=|:|of|is)?\s*"
        value = r"([a-z]\w*)" if "scale_type" in name else r"(\d[a-z0-9_.]*)"
        found = re.search(prefix + value, low)
        if found:
            extra[name] = scale_code(found[1]) if "scale_type" in name else _size(found[1])
    if extra:
        block = re.search(r"\bmx[ _-]*block(?:[ _-]*size)?\s*[=:]?\s*(\d[a-z0-9_.]*)", low)
        scale = re.search(r"(?<![a-z0-9])(?:b(16|32|128))?u?(e8(?:m0)?|e5m3|e4m3)(?![a-z0-9])", low)
        for side in "ab":
            if block:
                extra[f"mx_block_{side}"] = _size(block[1])
            if scale and not re.search(r"mxs[ab]|scale[ _-]?type[ _-]?[ab]\b", low):
                if scale[1]:
                    extra[f"mx_block_{side}"] = int(scale[1])
                extra[f"mx_scale_type_{side}"] = scale_code(scale[2])
    return extra
