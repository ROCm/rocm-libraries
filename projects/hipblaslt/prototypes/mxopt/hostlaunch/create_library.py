#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import os
import sys
root = Path(sys.argv[1])
case = sys.argv[2]
sys.path.insert(0, str(root/'workspace/checkout/projects/hipblaslt/tensilelite'))
from tensilelite.create_library.run import main
path = root/'workspace/libraries'/case
raise SystemExit(main([str(path/'logic'), str(path/'build'), 'HIP', '--architecture', 'gfx950', '--no-enumerate', '--library-format', 'msgpack', '--code-object-version', '4', '--cxx-compiler', str(root/'prefix/bin/amdclang++'), '--c-compiler', str(root/'prefix/bin/amdclang'), '--assembler', str(root/'prefix/llvm/bin/clang'), '--jobs', '12', '--verbose', '1']))
