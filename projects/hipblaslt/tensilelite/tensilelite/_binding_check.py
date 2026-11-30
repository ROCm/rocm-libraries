# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Fail early when TensileLite and rocisa come from different source trees, or when
a hipBLASLt build finds a rocisa other than the one it built.

Runs from tensilelite/__init__.py before anything imports rocisa. It only locates
rocisa (find_spec) and reads its _build_id.py as text; it never loads _rocisa.
Mode rules match rocisa/_binding_check.py (duplicated: rocisa cannot be imported here).
"""

import importlib.util
import os
import re
import sys

ENV_VAR = "TENSILELITE_BINDING_CHECK"
EXPECTED_ROCISA_ENV_VAR = "TENSILELITE_EXPECTED_ROCISA_DIR"
_MODES = ("error", "warn", "off")
_warned = set()


def binding_check_mode(value):
    """Map a TENSILELITE_BINDING_CHECK value to error, warn or off (default error)."""
    if not value:
        return "error"
    mode = value.strip().lower()
    if mode in _MODES:
        return mode
    print(f"WARNING: {ENV_VAR}={value!r} is not one of error, warn, off; using error.",
          file=sys.stderr)
    return "error"


def report(message, mode):
    """Raise ImportError (error), print once to stderr (warn) or stay silent (off)."""
    if not message or mode == "off":
        return
    if mode == "warn":
        if message not in _warned:
            _warned.add(message)
            print("WARNING: " + message, file=sys.stderr)
        return
    raise ImportError(message)


def parse_build_id(text):
    """Read the KEY = "value" lines of a _build_id.py as text; missing keys are absent."""
    return dict(re.findall(r'^\s*([A-Z_]+)\s*=\s*"(.*)"\s*$', text or "", re.MULTILINE))


def find_project_dir(tensilelite_pkg_dir):
    """Real path of the tensilelite project dir (holding tensilelite/ and rocisa/) of a
    source checkout, or None if packaged. No install ships rocisa/CMakeLists.txt."""
    project = os.path.dirname(os.path.realpath(tensilelite_pkg_dir))
    if os.path.isfile(os.path.join(project, "rocisa", "CMakeLists.txt")):
        return project
    return None


def _real(path):
    return os.path.normcase(os.path.realpath(path))


def check_rocisa_tree(tensilelite_pkg_dir, rocisa_origin, ident_text, mode,
                      expected_rocisa_dir=None):
    """Return the mismatch message (after reporting it per mode), or None if consistent.

    ident_text is the content of rocisa's _build_id.py, or None when it has none.
    expected_rocisa_dir (set by a hipBLASLt build) is the rocisa package that build made.
    """
    override = f"  To continue anyway: {ENV_VAR}=warn (or off)"
    if expected_rocisa_dir and _real(os.path.dirname(rocisa_origin)) != _real(expected_rocisa_dir):
        message = (
            "This build expects the rocisa it just built, but Python found a different one first.\n"
            f"  expected: {expected_rocisa_dir}\n"
            f"  found:    {rocisa_origin}\n"
            "  Likely cause: a rocisa installed in this Python (for example by "
            '"python -m invoke rocisa") takes priority over PYTHONPATH.\n'
            "  Fix: pip uninstall rocisa in this Python, or build with a Python that has no "
            "rocisa installed.\n"
            f"{override}"
        )
        report(message, mode)
        return message
    project = find_project_dir(tensilelite_pkg_dir)
    if project is None:
        return None  # installed/packaged TensileLite: the SDK flow, nothing to compare
    fix = f"  Fix: cd {project} && python -m invoke rocisa"
    ident = parse_build_id(ident_text) if ident_text is not None else {}
    source_root = ident.get("SOURCE_ROOT", "")
    if not source_root:
        message = (
            f"TensileLite runs from source tree {project}, but the rocisa binding at {rocisa_origin} "
            "carries no build identity\n"
            "(a ROCm SDK or other pre-built copy, or one built before this check existed).\n"
            f"{fix}\n{override}"
        )
    else:
        # SOURCE_ROOT is <tensilelite project>/rocisa.
        built_from = os.path.dirname(os.path.realpath(source_root))
        if _real(built_from) == _real(project):
            return None
        version = ident.get("STINKYTOFU_FULL_VERSION") or "unknown"
        message = (
            "TensileLite and rocisa come from different source trees.\n"
            f"  tensilelite: {tensilelite_pkg_dir} (tree {project})\n"
            f"  rocisa:      {rocisa_origin} (built from tree {built_from}, "
            f"stinkytofu {version})\n"
            f"{fix}   (or use {project}'s own virtual environment)\n{override}"
        )
    report(message, mode)
    return message


def check_binding_tree():
    """Gather the real inputs for check_rocisa_tree; no-op if rocisa is not importable."""
    mode = binding_check_mode(os.environ.get(ENV_VAR))
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    expected = os.environ.get(EXPECTED_ROCISA_ENV_VAR, "")
    if mode == "off" or (not expected and find_project_dir(pkg_dir) is None):
        return
    try:
        spec = importlib.util.find_spec("rocisa")
    except Exception:
        # Any finder failure (e.g. an import hook forbidding rocisa) means rocisa
        # cannot be located here; only a detected mismatch may fail the import.
        return
    if spec is None or not spec.origin or not os.path.isfile(spec.origin):
        return  # missing or a namespace package: the later ImportError is clearer
    ident_text = None
    for d in list(spec.submodule_search_locations or []) or [os.path.dirname(spec.origin)]:
        try:
            with open(os.path.join(d, "_build_id.py")) as f:
                ident_text = f.read()
            break
        except OSError:
            continue
    check_rocisa_tree(pkg_dir, spec.origin, ident_text, mode, expected)
