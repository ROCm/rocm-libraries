# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""TensileLite's configuration space as a document of fields and witnesses, nothing inferred.

``schema`` and ``evidence`` need only the standard library, so a reader without the
generator can import them. ``rules`` reads the generator's source files with ``ast`` and
does not import the generator. ``catalog``, ``probe``, ``activate``, ``config``,
``copies``, ``gates``, ``query`` and ``parity`` load the generator on first use. The
names in ``__all__`` resolve lazily to the module that defines them.
"""

import sys
from importlib import import_module
from types import ModuleType

_EXPORTS = {
    "SCHEMA": "schema",
    "activate": "activate",
    "activate_config": "config",
    "attach": "evidence",
    "build_catalog": "catalog",
    "classify": "schema",
    "consumed_records": "copies",
    "forecast_text": "evidence",
    "light": "schema",
    "region": "schema",
    "rule_inventory": "rules",
    "strip_evidence": "evidence",
    "strokes": "schema",
    "support": "schema",
    "validate_evidence": "evidence",
}

__all__ = sorted(_EXPORTS)


class _Package(ModuleType):
    """Keep each exported name the object it names.

    Importing a submodule binds it as an attribute of its package, so loading
    ``activate`` as a dependency of another submodule would put that module where the
    ``activate`` function belongs. The binding is redirected to the function.
    """

    def __setattr__(self, name, value):
        if (
            isinstance(value, ModuleType)
            and _EXPORTS.get(name) == name
            and value.__name__ == f"{__name__}.{name}"
        ):
            value = getattr(value, name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
