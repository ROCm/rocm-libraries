"""Select the rebuilt host library before Torch performs absolute SDK preloads."""
import os
from pathlib import Path
import rocm_sdk
_original_find = rocm_sdk.find_libraries
_overlay = Path(os.environ['MXOPT_HOST_OVERLAY']) / 'lib/libhipblaslt.so'
assert _overlay.is_file(), _overlay
def find_libraries(*shortnames):
    paths = []
    for name in shortnames:
        paths.extend([_overlay] if name == 'hipblaslt' else _original_find(name))
    return paths
rocm_sdk.find_libraries = find_libraries
