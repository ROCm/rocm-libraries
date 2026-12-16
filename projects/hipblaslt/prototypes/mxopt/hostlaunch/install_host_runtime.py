#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Install the pinned m13 Python archives and bind native SDK paths to one prefix."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import sysconfig
import urllib.parse

root = Path(sys.argv[1]).resolve()
archives = Path('/dev/shm/rkayaith-m13env-20261215/venv/archives')
packages = json.loads((root / 'python-packages.json').read_text())
paths = []
for package in packages:
    path = archives / urllib.parse.unquote(package['url'].rsplit('/', 1)[1])
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == package['hashes']['sha256'], path
    paths.append(str(path))
paths += [str(archives / name) for name in ('joblib-1.6.0-py3-none-any.whl', 'cloudpickle-3.1.3-py3-none-any.whl')]
# Unlink only our native adapters before uv uninstalls a previous wheel.
# uv must never traverse the shared immutable prefix during reinstall.
site = Path(sysconfig.get_path('purelib'))
for sdk in site.glob('_rocm_sdk*'):
    if sdk.is_dir() and '.dist-info' not in sdk.name:
        for child in sdk.iterdir():
            if child.is_symlink():
                child.unlink()
uv = root / 'tools/uv-x86_64-unknown-linux-gnu/uv'
subprocess.run([str(uv), 'pip', 'install', '--python', sys.executable, '--reinstall', '--no-deps', '--no-build-isolation', '--no-index', *paths], check=True)
site = Path(sysconfig.get_path('purelib'))
prefix = Path('/dev/shm/rkayaith-m13env-20261215/shared/develop-rocm')
records = []
for package_root in sorted(site.glob('_rocm_sdk*')):
    if not package_root.is_dir() or '.dist-info' in package_root.name:
        continue
    for child in sorted(package_root.iterdir()):
        if child.name == '__pycache__' or child.suffix == '.py':
            continue
        if child.is_symlink() or child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)
        target = prefix / child.name
        if target.exists():
            child.symlink_to(target, target_is_directory=target.is_dir())
            records.append(dict(path=str(child), target=str(target)))
(root/'runtime-native-adapter.json').write_text(json.dumps(records, indent=2)+'\n')
print('HOST_RUNTIME_INSTALLED', flush=True)
