################################################################################
#
# Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

# Even though we don't support python 2, this is still packaged sometimes with python 2.
from __future__ import print_function
from os import path

# Reject a rocisa built from another source tree on its first import (looks nothing up now).
from ._binding_check import install_rocisa_check as _install_rocisa_check
_install_rocisa_check()
del _install_rocisa_check

# Compatibility generator version written to logic and configuration files.
GENERATOR_VERSION = "5.0.0"
__version__ = GENERATOR_VERSION

# Compatibility-only filesystem-style root. Production code that reads bundled
# resources should use tensilelite.resources.
ROOT_PATH: str = path.dirname(__file__)

def PrintTensileRoot():
    print(ROOT_PATH, end='')

__all__ = ["GENERATOR_VERSION", "__version__", "ROOT_PATH"]
