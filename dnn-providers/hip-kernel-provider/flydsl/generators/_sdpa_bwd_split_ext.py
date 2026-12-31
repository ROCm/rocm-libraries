# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Non-gfx1250 SDPA backward generator extensions applied on top of ``_sdpa_bwd_cdna_build``.

``gen_sdpa_gfx1250_bwd`` hashes ``_sdpa_bwd_cdna_build.py`` into the ``gfx1250`` backward cohort
manifest (``ALMIOPEN-3860`` tracks regenerating the ``gfx1250`` cohort with the pinned external
``DEVICE_CODEGEN_ROCM`` SDK). Keeping these non-``gfx1250`` extensions in a sibling module lets
every non-``gfx1250`` backward op include them in its own ``inputs_sha256`` via static import while
leaving ``_sdpa_bwd_cdna_build.py`` byte-for-byte untouched for ``gfx1250`` provenance.
"""

from __future__ import annotations

from . import _sdpa_bwd_cdna_build as _cdna
from ._sdpa_bwd_spec import FP32, Spec, U2_SPLIT_Q_SYMBOLS, U2_SYMBOLS

_INSTALLED = False

_SPLIT_REDUCE_VARLEN_ARGS = (
    ("seqinfo_0", "ptr"),
    ("seqinfo_1", "ptr"),
    ("varlen_bits", "i32"),
    ("off_out", "ptr"),
    ("mul_out", "i64"),
)


def install() -> None:
    """Register the non-gfx1250 backward ABI, geometry, and compiler-hint extensions idempotently."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    if "dkdv_u2_split_q" not in _cdna._PARAMS:
        _cdna._PARAMS["dkdv_u2_split_q"] = _cdna._with_num_head_v(
            _cdna._PARAMS["dkdv_split_q"]
        )

    split_reduce_params = _cdna._PARAMS["dkdv_split_reduce"]
    if not any(name == "seqinfo_0" for name, _ in split_reduce_params):
        _cdna._PARAMS["dkdv_split_reduce"] = (
            split_reduce_params + _SPLIT_REDUCE_VARLEN_ARGS
        )

    _cdna._FIXED_BLOCK["dsink_reduce"] = 256

    orig_geometry_of = _cdna.geometry_of

    def geometry_of(built: _cdna.Built) -> dict:
        out = orig_geometry_of(built)
        if built.spec.dtype == FP32 and built.spec.kernel == "dkdv":
            out = dict(out)
            out["block_q"] = built.knobs.family().bq
        return out

    _cdna.geometry_of = geometry_of

    orig_hints_of = _cdna._hints_of

    def _hints_of(mod, spec: Spec) -> dict:
        out = orig_hints_of(mod, spec)
        if (
            spec.arch == "gfx950"
            and spec.dtype in ("bf16", "f16")
            and spec.tile == 512
            and not spec.padded
            and spec.kernel == "dq"
            and not _cdna.reduce_symbol_of(spec)
            and spec.cls == "causal"
        ):
            llvm_opts = out.get("llvm_options")
            if llvm_opts and llvm_opts.get("amdgpu-sched-strategy") == "iterative-ilp":
                llvm_opts = dict(llvm_opts)
                del llvm_opts["amdgpu-sched-strategy"]
                out = dict(out)
                if llvm_opts:
                    out["llvm_options"] = llvm_opts
                else:
                    del out["llvm_options"]
        return out

    _cdna._hints_of = _hints_of

    orig_params_key = _cdna._params_key

    def _params_key(spec: Spec) -> str:
        if spec.kernel == "dkdv" and spec.u2 and spec.split_q:
            return "dkdv_u2_split_q"
        return orig_params_key(spec)

    _cdna._params_key = _params_key

    orig_verify_u2_symbol = _cdna.verify_u2_symbol

    def verify_u2_symbol(spec: Spec, symbol: str, where: str) -> None:
        if spec.u2 and spec.kernel == "dkdv" and spec.split_q:
            want = U2_SPLIT_Q_SYMBOLS[spec.arch]
            if symbol != want:
                raise _cdna.GeneratorError(
                    f"{where}: a u2={spec.u2} {spec.kernel} object on {spec.arch} must define "
                    f"{want!r}, found {symbol!r}"
                )
            return
        orig_verify_u2_symbol(spec, symbol, where)

    _cdna.verify_u2_symbol = verify_u2_symbol


install()
