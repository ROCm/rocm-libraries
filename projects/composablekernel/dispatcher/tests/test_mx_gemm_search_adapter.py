"""Tests for the MX GEMM build function's error records
(mx_gemm_utils.setup_multiple_mx_gemm_dispatchers). No GPU: builds are faked.
Kernel names come from the real codegen (--list-name)."""

import sys
from pathlib import Path

DISPATCHER_DIR = Path(__file__).resolve().parent.parent
GEMM_TE_DIR = DISPATCHER_DIR.parent / "tile_engine" / "ops" / "gemm"
MX_CONFIGS = GEMM_TE_DIR / "mx_gemm" / "configs"
for _p in (
    DISPATCHER_DIR / "python",
    DISPATCHER_DIR / "codegen",
    GEMM_TE_DIR,
    GEMM_TE_DIR.parent / "common",
):
    sys.path.insert(0, str(_p))
import gemm_full_benchmark as gfb  # noqa: E402
import mx_gemm_utils as mx  # noqa: E402

TUNING_SWEEP = MX_CONFIGS / "comp_tdm_scheduled_tuning_gfx1250.json"
# The first kernel of each tile_m, cluster size and split_b setting of the sweep.
CFGS = list(
    {
        (c.tile_m, c.tuning["cluster_dim"], c.tuning["split_b_lds_read"]): c
        for c in reversed(mx.expand_mx_sweep(TUNING_SWEEP, "gfx1250", dtype="fp4"))
    }.values()
)[::-1]
A, B, C, D = (c.name for c in CFGS[:4])


# --------------------------------------------------------- build function


def test_build_step_records_failures_and_timeouts():
    errors = {}
    fail = [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('x.hpp:3: error: bad'); sys.exit(1)",
    ]
    assert mx._step(fail, 30, "Compile", errors, "k1") is False
    assert errors["k1"] == "Compile failed:\nx.hpp:3: error: bad"
    assert gfb.build_failure_summary(errors["k1"]).startswith("Compile failed")
    slow = [sys.executable, "-c", "import time; time.sleep(5)"]
    assert mx._step(slow, 0.2, "Codegen", errors, "k2") is False
    assert errors["k2"] == "Codegen failed: timed out after 0.2 s"
    assert mx._step([sys.executable, "-c", "pass"], 30, "Compile", None, "k3") is True


def test_build_function_passes_the_timeout_and_records_errors(tmp_path, monkeypatch):
    seen = []

    def gen(cfg, headers_dir, timeout=None, errors=None):
        seen.append(("gen", timeout))
        errors[cfg.name] = "Codegen failed: no x.hpp written"
        return None

    monkeypatch.setattr(mx, "_generate_kernel", gen)
    errors = {}
    out = mx.setup_multiple_mx_gemm_dispatchers(
        CFGS[:2],
        output_dir=tmp_path,
        gfx_arch="gfx1250",
        max_workers=2,
        errors=errors,
        build_timeout=77,
    )
    assert out == [None, None]
    assert seen == [("gen", 77)] * 2
    assert set(errors) == {A, B}
