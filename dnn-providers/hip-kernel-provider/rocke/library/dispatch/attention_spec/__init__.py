# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Describe an attention problem in JSON; rocKE tailors the internal request.

A user-facing entry point beside the internal requests (``dispatch.attention``,
``dispatch.attention_bwd``) and the hipDNN translation (``dispatch.sdpa``). Like
``dispatch.sdpa`` it registers no candidates. See ``README.md`` for the format.

This package currently provides the spec itself (:mod:`.spec`, stdlib only).
Tailoring, ``explain`` and ``run`` build on it.
"""

from .spec import (
    SCHEMA_VERSION,
    SPEC_LIST_SCHEMA,
    AttentionSpec,
    Bias,
    BwdBlock,
    Dropout,
    Expert,
    Fp8,
    FwdBlock,
    HeadDim,
    Heads,
    Inputs,
    KvCache,
    Mask,
    SeqLen,
    SpecError,
    SpecList,
    Strides,
    Target,
    Varlen,
    load_spec,
    load_spec_list,
    spec_identity,
)

__all__ = [
    "SCHEMA_VERSION",
    "SPEC_LIST_SCHEMA",
    "AttentionSpec",
    "Bias",
    "BwdBlock",
    "Dropout",
    "Expert",
    "Fp8",
    "FwdBlock",
    "HeadDim",
    "Heads",
    "Inputs",
    "KvCache",
    "Mask",
    "SeqLen",
    "SpecError",
    "SpecList",
    "Strides",
    "Target",
    "Varlen",
    "load_spec",
    "load_spec_list",
    "spec_identity",
]
