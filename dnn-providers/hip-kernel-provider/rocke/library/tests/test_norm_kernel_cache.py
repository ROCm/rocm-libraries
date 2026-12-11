# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only tests of the norm AOT cache keys and the torch-free batchnorm tooling."""

import os
import subprocess
import sys

from benchmarks.common import norm_kernel_cache as nkc
from rocke.instances.common.batchnorm2d import BatchNorm2DSpec


def _spec(training):
    return BatchNorm2DSpec(n=1, c=1, h=1, w=1, dynamic=True, training=training)


def _named_key(kernel_name):
    # the name + code-digest key of the multi-kernel helpers (split, NHWC, RO, stats)
    return nkc._hashed_path("d", "batchnorm2d_nhwc_", f"nhwc|fp16|gfx950|{kernel_name}")


def test_abi_version_is_part_of_every_named_key(monkeypatch):
    # inference kernels keep their names and geometry across an ABI change (the
    # var_eps kernels of ABI v4 became the single flag-driven kernels of v5), so
    # the kernel name alone cannot keep an old entry from serving the new signature
    from rocke.dispatch.families import batchnorm as dsp

    kn = _spec(False).kernel_name()
    now = _named_key(kn)
    monkeypatch.setattr(dsp, "BATCHNORM_ABI_VERSION", "hipkg-batchnorm2d/v4")
    assert _named_key(kn) != now
    assert dsp.BATCHNORM_ABI_VERSION != "hipkg-batchnorm2d/v5"


def test_inference_kernel_name_does_not_carry_the_stat_form():
    # both statistic forms run the one kernel: nothing in the name distinguishes them
    assert "ivar" not in _spec(False).kernel_name()


def test_compile_candidate_cached_keys_train_and_infer_apart(tmp_path, monkeypatch):
    # one candidate name, two modes: the lowered content differs, so two files
    import rocke.helpers.compile as compile_mod

    class _Lowered:
        def __init__(self, kdef):
            self.llvm_text = repr(kdef)

    monkeypatch.setattr(
        compile_mod, "lower_kernel_for_comgr", lambda kdef, arch: _Lowered(kdef)
    )
    monkeypatch.setattr(nkc, "comgr_input_key", lambda ci: str(abs(hash(ci.llvm_text))))
    calls = []

    def fake_compile(spec, cand, *, arch):
        calls.append(spec.training)
        return {"training": spec.training}

    monkeypatch.setattr(nkc, "compile_candidate", fake_compile)
    cand = type(
        "Cand",
        (),
        {
            "name": "batchnorm2d_batchnorm_dyn_b256_v4",
            "build": lambda self, spec, arch: spec.kernel_name(),
        },
    )()
    got = [
        nkc.compile_candidate_cached(
            _spec(t),
            cand,
            arch="gfx950",
            cache_dir=str(tmp_path),
            family="batchnorm2d",
            dims={"n": 8, "c": 64, "h": 14, "w": 14},
            dtype="fp16",
        )
        for t in (True, False)
    ]
    assert got == [{"training": True}, {"training": False}]
    assert len(list(tmp_path.glob("*.pkl"))) == 2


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
    kn = _spec(True).kernel_name()
    # the toolchain flavor is part of the key (stand-in names, no real pin)
    monkeypatch.setattr(nkc, "_llvm_flavor", lambda: "flavor-a")
    k20 = _named_key(kn)
    monkeypatch.setattr(nkc, "_llvm_flavor", lambda: "flavor-b")
    k24 = _named_key(kn)
    assert k20 != k24
    # an edit to any rocke source (here simulated through the digest) is a miss
    monkeypatch.setattr(nkc, "_SOURCE_DIGEST", "edited-helper")
    assert _named_key(kn) != k24


def test_key_misses_when_backend_or_engine_file_changes(monkeypatch, tmp_path):
    import importlib

    kn = _spec(True).kernel_name()
    monkeypatch.setattr(nkc, "_llvm_flavor", lambda: "flavor-a")

    # the lowering backend is part of the key (default cpp vs python)
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    k_py = _named_key(kn)
    monkeypatch.setenv("ROCKE_BACKEND", "cpp")
    k_cpp = _named_key(kn)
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
        return _named_key(kn)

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
