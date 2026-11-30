# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check that the loaded libstinkytofu is the one this rocisa was built with.

Pure Python with no import of the compiled module, so tests can load it by path.
TensileLite's own tree check (tensilelite/_binding_check.py) shares the mode rules.
"""

import os
import re
import sys

ENV_VAR = "TENSILELITE_BINDING_CHECK"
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


def _check_stinkytofu_location(maps_text, rocisa_so_path, stinkytofu_lib_dir,
                               allow_ancestor_dirs=False):
    """Return the first mapped libstinkytofu outside the allowed dirs, else None.

    Allowed: the real directory of _rocisa, the recorded STINKYTOFU_LIB_DIR, and,
    with allow_ancestor_dirs (installed integrated builds), any directory that
    contains _rocisa's, such as <prefix>/lib for <prefix>/lib/hipblaslt/rocisa.
    """
    rocisa_dir = os.path.realpath(os.path.dirname(rocisa_so_path))
    allowed = {rocisa_dir}
    if stinkytofu_lib_dir:
        allowed.add(os.path.realpath(stinkytofu_lib_dir))
    for line in (maps_text or "").splitlines():
        fields = line.split(None, 5)
        if len(fields) < 6 or not fields[5].startswith("/"):
            continue
        path = fields[5].strip()
        if not os.path.basename(path).startswith("libstinkytofu.so"):
            continue
        lib_dir = os.path.realpath(os.path.dirname(path))
        if lib_dir in allowed:
            continue
        if allow_ancestor_dirs and rocisa_dir.startswith(lib_dir.rstrip(os.sep) + os.sep):
            continue
        return path
    return None


def stinkytofu_location_message(rocisa_so_path, loaded_path, stinkytofu_lib_dir,
                                ld_library_path):
    expected = os.path.dirname(rocisa_so_path)
    if stinkytofu_lib_dir:
        expected += f" or {stinkytofu_lib_dir}"
    return (
        "rocisa loaded a libstinkytofu that was not built with it.\n"
        f"  _rocisa:       {rocisa_so_path}\n"
        f"  libstinkytofu: {loaded_path}   (expected in {expected})\n"
        f"  Likely cause: LD_LIBRARY_PATH ({ld_library_path or 'unset'}), or an earlier "
        '"import stinkytofu" from another build.\n'
        "  Fix: remove that LD_LIBRARY_PATH entry, or import rocisa first, or rebuild with: "
        "python -m invoke rocisa\n"
        f"  To continue anyway: {ENV_VAR}=warn (or off)"
    )


def load_failure_hint(error_text, ld_library_path):
    """Lines to append to a failed _rocisa import that points at libstinkytofu, else None."""
    if "undefined symbol" not in error_text and "libstinkytofu" not in error_text:
        return None
    return (
        "  Likely cause: a libstinkytofu from another build was loaded (or none was found).\n"
        f"  LD_LIBRARY_PATH: {ld_library_path or 'unset'}\n"
        "  Fix: remove the LD_LIBRARY_PATH entry that holds the other libstinkytofu, "
        "or rebuild with: python -m invoke rocisa"
    )


def check_loaded_stinkytofu(rocisa_so_path, package_dir):
    """Run the location check for the imported _rocisa (Linux only, else a no-op)."""
    mode = binding_check_mode(os.environ.get(ENV_VAR))
    if mode == "off" or not sys.platform.startswith("linux"):
        return
    try:
        with open(os.path.join(package_dir, "_build_id.py")) as f:
            ident = parse_build_id(f.read())
    except OSError:
        return
    lib_dir = ident.get("STINKYTOFU_LIB_DIR", "")
    flavor = ident.get("BUILD_FLAVOR", "")
    if not lib_dir and flavor != "dev":
        return  # static StinkyTofu (or unknown build): no libstinkytofu to check
    try:
        with open("/proc/self/maps") as f:
            maps_text = f.read()
    except OSError:
        return
    loaded = _check_stinkytofu_location(maps_text, rocisa_so_path, lib_dir,
                                        allow_ancestor_dirs=(flavor == "integrated"))
    if loaded:
        report(stinkytofu_location_message(rocisa_so_path, loaded, lib_dir,
                                           os.environ.get("LD_LIBRARY_PATH")), mode)
