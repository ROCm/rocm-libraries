# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Describe an attention problem in JSON; rocKE tailors the internal request.

A user-facing entry point beside the internal requests (``dispatch.attention``,
``dispatch.attention_bwd``) and the hipDNN translation (``dispatch.sdpa``). Like
``dispatch.sdpa`` it registers no candidates. See ``README.md`` for the format.

- :mod:`.spec`: Form A minimal spec (stdlib and ``rocke`` only), re-exported here.
- :mod:`.request_input`: Form B full request document (``RequestDoc``,
  ``load_request``, ``from_request``, ``request_identity``, ``request_document``).
- :mod:`.inputs`: unified loader (``load_input``, ``load_inputs``) accepting
  Form A specs, Form B request documents, and mixed spec lists.
- :mod:`.tailor`: ``tailor(spec_or_doc)``, one tailored request per direction,
  built by :mod:`.tailor_fwd` (``AttentionRequest``) and :mod:`.tailor_bwd`
  (``AttentionBwdRequest``) on the target :mod:`.target` resolves.
- :mod:`.explain`: ``explain`` / ``supports`` (and per direction, and
  ``explain_hipdnn_fwd`` / ``explain_hipdnn_bwd`` for a hipDNN graph), without a GPU.
- :mod:`.from_hipdnn`: hipDNN ``SdpaAttributes`` / ``SdpaBackwardAttributes``
  nodes -> spec.
- :mod:`.run`: ``run(spec_or_doc)`` launches the selection on the local GPU and
  checks it against the float64 reference (``DirectionRun``, ``NotRunnable``);
  needs a GPU.
- :mod:`.cli`: the ``rocke-attention-spec`` command (``validate``, ``explain``,
  ``tailor``, ``run``).
- :mod:`.features`: generates ``FEATURES.md``, what each arch serves.
Import those from their modules: they pull in the dispatch and kernel packages,
which loading a spec does not need.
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
