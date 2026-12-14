# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check that the generator's Python can load the staged rocisa package."""

from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import sys


def main() -> None:
    native_root, extension_path, min_python_minor = sys.argv[1:]
    extension = Path(extension_path)
    if sys.version_info < (3, int(min_python_minor)):
        raise ImportError(f"The staged _rocisa requires Python >= 3.{min_python_minor}")
    if extension.name not in {f"_rocisa{suffix}" for suffix in EXTENSION_SUFFIXES}:
        raise ImportError(
            f"{extension.name} does not match the ABI of Python "
            f"{sys.version_info.major}.{sys.version_info.minor}"
        )
    # Run with -I -S so site packages and editable finders cannot mask a bad
    # staged install. Import through the wrapper for its ABI and DLL handling.
    sys.path.insert(0, str(native_root))
    module = import_module("rocisa._rocisa")
    loaded = Path(module.__file__).resolve()
    if loaded != extension.resolve():
        raise ImportError(f"Expected staged _rocisa at {extension}, loaded {loaded}")


if __name__ == "__main__":
    main()
