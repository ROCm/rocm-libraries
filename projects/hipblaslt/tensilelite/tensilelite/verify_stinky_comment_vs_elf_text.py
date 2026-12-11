# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Verify generated ELF files with the selected ROCm toolchain."""

from pathlib import Path

from tensilelite_verify_stinky_elf_text import main
from tensilelite_verify_stinky_elf_text import verify_stinky_paths as _verify_stinky_paths

from ._runtime import executable_search_paths


def verify_stinky_paths(s_path: Path, o_path: Path) -> tuple[int, str, str]:
    return _verify_stinky_paths(s_path, o_path, search_paths=executable_search_paths)


if __name__ == "__main__":
    raise SystemExit(main())
