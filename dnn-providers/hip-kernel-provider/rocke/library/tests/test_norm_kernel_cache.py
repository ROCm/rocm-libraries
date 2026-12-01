# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only tests of the norm AOT cache keys and the torch-free batchnorm tooling."""

import os
import subprocess
import sys

from benchmarks.common.norm_kernel_cache import cache_key
from rocke.instances.common.batchnorm2d import BatchNorm2DSpec

_COMMON = dict(
    family="batchnorm2d",
    dims={"n": 8, "c": 64, "h": 14, "w": 14},
    dtype="fp16",
    arch="gfx950",
    candidate_name="batchnorm2d_batchnorm_dyn_b256_v4",
    dynamic=True,
)


def _spec(training, stat_form="var_eps"):
    return BatchNorm2DSpec(
        n=1, c=1, h=1, w=1, dynamic=True, training=training, stat_form=stat_form
    )


def test_train_and_infer_binaries_get_distinct_keys():
    # one candidate name serves both modes; the kernel name carries the mode
    train = cache_key(**_COMMON, kernel_name=_spec(True).kernel_name())
    infer = cache_key(**_COMMON, kernel_name=_spec(False).kernel_name())
    assert train != infer


def test_inference_stat_forms_get_distinct_keys():
    # var_eps and inv_var inference are different ABIs behind one candidate name
    a = cache_key(**_COMMON, kernel_name=_spec(False, "var_eps").kernel_name())
    b = cache_key(**_COMMON, kernel_name=_spec(False, "inv_var").kernel_name())
    assert a != b


def test_static_inference_stat_forms_get_distinct_keys():
    # shape-specialised kernels: the dims are in the key, the stat_form must be too
    common = {**_COMMON, "dynamic": False, "dims": {"n": 2, "c": 4, "h": 3, "w": 3}}
    a = cache_key(**common, kernel_name=_spec(False, "var_eps").kernel_name())
    b = cache_key(**common, kernel_name=_spec(False, "inv_var").kernel_name())
    assert a != b


def test_compile_candidate_cached_keys_train_and_infer_apart(tmp_path, monkeypatch):
    # drives the real cache entry point: one candidate name, two modes, two files
    from benchmarks.common import norm_kernel_cache as nkc

    calls = []

    def fake_compile(spec, cand, *, arch):
        calls.append(spec.training)
        return {"training": spec.training}

    monkeypatch.setattr(nkc, "compile_candidate", fake_compile)
    cand = type("Cand", (), {"name": _COMMON["candidate_name"]})()
    got = [
        nkc.compile_candidate_cached(
            _spec(t),
            cand,
            arch="gfx950",
            cache_dir=str(tmp_path),
            family="batchnorm2d",
            dims=_COMMON["dims"],
            dtype="fp16",
        )
        for t in (True, False)
    ]
    assert got == [{"training": True}, {"training": False}]
    assert len(list(tmp_path.glob("*.pkl"))) == 2


def test_dynamic_key_is_shape_free():
    a = cache_key(**_COMMON, kernel_name="k")
    b = cache_key(
        **{**_COMMON, "dims": {"n": 1, "c": 3, "h": 5, "w": 7}}, kernel_name="k"
    )
    assert a == b


def test_dtype_and_arch_are_part_of_the_key():
    base = cache_key(**_COMMON, kernel_name="k")
    assert cache_key(**{**_COMMON, "dtype": "bf16"}, kernel_name="k") != base
    assert cache_key(**{**_COMMON, "arch": "gfx942"}, kernel_name="k") != base


def test_batchnorm_tooling_imports_without_torch():
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"  # any import of torch raises
        "import benchmarks.common.benchmark_batchnorm2d_aot\n"
        "import benchmarks.common.norm_ro_launch\n"
        "import benchmarks.common.norm_split_launch\n"
        "import benchmarks.common.norm_kernel_cache\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr


def test_key_misses_when_flavor_or_source_changes(monkeypatch):
    from benchmarks.common import norm_kernel_cache as nkc

    kn = _spec(True).kernel_name()
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", "llvm20")
    k20 = cache_key(**_COMMON, kernel_name=kn)
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", "llvm24")
    k24 = cache_key(**_COMMON, kernel_name=kn)
    assert k20 != k24
    # an edit to any rocke source (here simulated through the digest) is a miss
    monkeypatch.setattr(nkc, "_SOURCE_DIGEST", "edited-helper")
    assert cache_key(**_COMMON, kernel_name=kn) != k24


def test_key_misses_when_backend_or_engine_file_changes(monkeypatch, tmp_path):
    import importlib

    from benchmarks.common import norm_kernel_cache as nkc

    kn = _spec(True).kernel_name()
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", "llvm20")

    # the lowering backend is part of the key (default cpp vs python)
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    k_py = cache_key(**_COMMON, kernel_name=kn)
    monkeypatch.setenv("ROCKE_BACKEND", "cpp")
    k_cpp = cache_key(**_COMMON, kernel_name=kn)
    assert k_py != k_cpp

    # the engine file import_engine() would load is part of the key: edit a real
    # file in a temp tree and drop the once-per-process digest
    for name in nkc._ENGINE_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    engine = tmp_path / "rocke_engine.py"

    def key_for(content):
        if content is None:
            engine.unlink(missing_ok=True)
        else:
            engine.write_text(content)
        importlib.invalidate_caches()
        monkeypatch.setattr(nkc, "_ENGINE_DIGEST", None)
        return cache_key(**_COMMON, kernel_name=kn)

    k_a = key_for("ENGINE = 'a'\n")
    k_a_again = key_for("ENGINE = 'a'\n")
    k_b = key_for("ENGINE = 'b'\n")
    k_none = key_for(None)
    assert k_a == k_a_again
    assert len({k_a, k_b, k_none}) == 3


def test_ro_run_check_reads_err():
    import numpy as np
    import pytest

    from benchmarks.common.norm_ro_launch import RoRun

    class _Err:
        def __init__(self, v):
            self.v = v

        def read(self):
            return np.array([self.v], dtype=np.int32)

    run = RoRun.__new__(RoRun)  # no device: only ``err`` matters for check()
    run.err = _Err(0)
    run.check()
    for bad in (1, 7):
        run.err = _Err(bad)
        with pytest.raises(RuntimeError, match="timed out"):
            run.check()
