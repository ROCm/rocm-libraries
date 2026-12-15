#!/bin/bash
set -euo pipefail
cd /workspace
python3 -m venv /venv
source /venv/bin/activate
python -m pip install --no-cache-dir --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --no-deps --report results/torch-pip-report.json environment/wheels/torch-2.16.0a0+rocm10.3.0a20261127-cp312-cp312-linux_x86_64.whl
python -m pip install --no-cache-dir --report results/rocm-python-pip-report.json --extra-index-url https://nightly.repo.amd.com/rocm/whl-next/ 'rocm==10.3.0a20261127' 'rocm-sdk-core==10.3.0a20261127' 'rocm-sdk-libraries==10.3.0a20261127' 'rocm-sdk-device-gfx950==10.3.0a20261127' 'amd-torch-device-gfx950==2.16.0a0+rocm10.3.0a20261127' 'triton==3.9.0+gitb7ddcf86.rocm10.3.0a20261127' 'rocm-bootstrap==0.3.0'
python -m pip install --no-cache-dir --report results/python-dependencies-pip-report.json filelock 'typing-extensions>=4.15.0' 'setuptools>=77.0.3' sympy networkx jinja2 fsspec numpy pybind11 ninja pandas pyyaml psutil einops packaging msgpack 'flydsl==0.4.0' pyzstd
python patches/repoint_rocm_packages.py
