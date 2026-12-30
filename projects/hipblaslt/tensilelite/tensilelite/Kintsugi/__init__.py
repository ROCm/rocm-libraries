# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Plan launch overrides and structural edits of incumbent kernels, without selecting replacements.

Public names load their modules on first use, so ``tensilelite.Kintsugi.parameters``
stays importable without loading the kernel generator.
"""

from importlib import import_module

_EXPORTS = {
    "DerivationTrace": "derivation_trace",
    "Fingerprint": "fingerprint",
    "LegalityChecker": "legality",
    "LegalityVerdict": "legality",
    "StructuralParameter": "structure",
    "TunableParameter": "parameters",
    "UnsupportedIncumbent": "legality",
    "canonical_json": "schema",
    "check_patched": "structure",
    "evaluate_edit": "structure",
    "fingerprint_groups": "fingerprint",
    "load_logic": "logic_loader",
    "plan_candidates": "planner",
    "plan_structure": "structure",
    "solution_fingerprints": "planner",
    "structural_parameter": "structure",
    "structural_parameters": "structure",
    "trace_derivation": "derivation_trace",
    "tunable_parameter": "parameters",
    "tunable_parameters": "parameters",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
