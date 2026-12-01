# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Fail on the first ``import rocisa`` when rocisa was built from another source tree.

Only a TensileLite source tree is checked, and only against a developer rocisa
(``python -m invoke rocisa``), which carries ``_build_info.py``. Importing
tensilelite installs a meta-path finder and looks nothing up; the check runs when
something first imports rocisa. ``_build_info.py`` is read as text, never imported.
Mode rules match rocisa/_binding_check.py (duplicated: rocisa cannot be imported here).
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


def parse_build_info(text):
    """Read the KEY = "value" lines of a _build_info.py as text; missing keys are absent."""
    return dict(re.findall(r'^\s*([A-Z_]+)\s*=\s*"(.*)"\s*$', text or "", re.MULTILINE))


def _is_project_dir(path):
    return os.path.isfile(os.path.join(path, "rocisa", "CMakeLists.txt"))


def find_project_dir(tensilelite_pkg_dir):
    """Real path of the tensilelite project dir (holding tensilelite/ and rocisa/) of a
    source checkout, or None if packaged. No install ships rocisa/CMakeLists.txt."""
    project = os.path.dirname(os.path.realpath(tensilelite_pkg_dir))
    return project if _is_project_dir(project) else None


def built_from_project_dir(source_root):
    """The tensilelite project dir a rocisa SOURCE_ROOT (<project>/rocisa/rocisa) is in."""
    d = os.path.realpath(source_root)
    while True:
        if _is_project_dir(d):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    # The recorded tree is gone (or moved): fall back to the documented layout.
    return os.path.dirname(os.path.dirname(os.path.realpath(source_root)))


def _real(path):
    return os.path.normcase(os.path.realpath(path))


def check_rocisa_tree(tensilelite_pkg_dir, rocisa_origin, build_info_text, mode):
    """Return the mismatch message (after reporting it per mode), or None if consistent.

    build_info_text is the content of rocisa's _build_info.py, or None when it has
    none (packaged, integrated or tox-wheel rocisa: nothing to compare).
    """
    project = find_project_dir(tensilelite_pkg_dir)
    if project is None or build_info_text is None:
        return None
    source_root = parse_build_info(build_info_text).get("SOURCE_ROOT", "")
    if not source_root:
        return None
    built_from = built_from_project_dir(source_root)
    if _real(built_from) == _real(project):
        return None
    message = (
        "TensileLite and rocisa come from different source trees.\n"
        f"  tensilelite: {tensilelite_pkg_dir} (tree {project})\n"
        f"  rocisa:      {rocisa_origin} (built from tree {built_from})\n"
        f"  Fix: cd {project} && python -m invoke rocisa   "
        f"(or use {project}'s own virtual environment)\n"
        f"  To continue anyway: {ENV_VAR}=warn (or off)"
    )
    report(message, mode)
    return message


def _read_build_info(spec_dirs):
    for d in spec_dirs:
        try:
            with open(os.path.join(d, "_build_info.py")) as f:
                return f.read()
        except OSError:
            continue
    return None


def _check_location(tensilelite_pkg_dir, origin, search_dirs, mode):
    if not origin:
        return None
    dirs = list(search_dirs or []) or [os.path.dirname(origin)]
    return check_rocisa_tree(tensilelite_pkg_dir, origin, _read_build_info(dirs), mode)


class RocisaTreeFinder:
    """Meta-path finder, first in sys.meta_path, that checks rocisa before its import.

    It finds nothing itself (None for every other name). For ``rocisa`` it asks the
    finders after it, checks what they found, removes itself and returns that spec,
    so the import loads exactly what was checked. (Returning None after removing
    itself would make the import system, which is iterating sys.meta_path, skip
    the next finder.)
    """

    _tensilelite_binding_check = True  # marker: install once per process

    def __init__(self, tensilelite_pkg_dir):
        self._pkg_dir = tensilelite_pkg_dir
        self._busy = False

    def _locate_rocisa(self):
        for finder in list(sys.meta_path):
            if finder is self or getattr(finder, "_tensilelite_binding_check", False):
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec("rocisa", None)
            if spec is not None:
                return spec
        return None

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "rocisa" or self._busy:
            return None
        self._busy = True  # another finder may look rocisa up itself
        try:
            spec = self._locate_rocisa()
        finally:
            self._busy = False
        mode = binding_check_mode(os.environ.get(ENV_VAR))
        if spec is not None and mode != "off":
            # Raises in error mode; the finder then stays so a retry raises too.
            _check_location(self._pkg_dir, spec.origin, spec.submodule_search_locations, mode)
        self.remove()
        return spec

    def remove(self):
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass


def install_rocisa_check():
    """Hook the check into the first ``import rocisa`` (source-tree TensileLite only)."""
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    if find_project_dir(pkg_dir) is None:
        return  # installed/packaged TensileLite: nothing to compare
    rocisa = sys.modules.get("rocisa")
    if rocisa is not None:
        spec = getattr(rocisa, "__spec__", None)
        _check_location(pkg_dir, getattr(rocisa, "__file__", None),
                        getattr(spec, "submodule_search_locations", None),
                        binding_check_mode(os.environ.get(ENV_VAR)))
        return
    if any(getattr(f, "_tensilelite_binding_check", False) for f in sys.meta_path):
        return
    sys.meta_path.insert(0, RocisaTreeFinder(pkg_dir))
