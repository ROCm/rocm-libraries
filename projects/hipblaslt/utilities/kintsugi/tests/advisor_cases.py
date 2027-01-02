# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Small logic trees of shipped files and a fake hipblaslt-bench, for CPU tests."""

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

HIPBLASLT = Path(__file__).resolve().parents[3]
SHIPPED = HIPBLASLT / "library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
FILES = (
    "aquavanjaram/gfx942/Equality/aquavanjaram_Cijk_Ailk_Bljk_HHS_BH_UserArgs.yaml",
    "aquavanjaram/gfx942/FreeSize/aquavanjaram_Cijk_Ailk_Bljk_HHS_BH_UserArgs.yaml",
    "aquavanjaram/gfx942/Equality/aquavanjaram_Cijk_Ailk_Bljk_BBS_BH_Bias_UserArgs.yaml",
)
HHS = FILES[0]
BIAS = FILES[2]
# The wide tree adds a fused all-to-all gfx950 GEMM beside the plain one, a gfx950 family of
# handwritten kernels, and the gfx942 Stream-K file of the HHS family.
A2A = "gfx950/gfx950/Equality/gfx950_Cijk_Alik_Bljk_BBS_BH_A2AGemm_UserArgs.yaml"
BBS_TN = "gfx950/gfx950/Equality/gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml"
HANDWRITTEN = "gfx950/gfx950/Range/gfx950_Cijk_Alik_Bljk_HHS_BH_UserArgs.yaml"
STREAM_K = "aquavanjaram/gfx942/StreamK/gfx942_Cijk_Ailk_Bljk_HHS_BH_UserArgs.yaml"
WIDE = (A2A, BBS_TN, HANDWRITTEN, STREAM_K, HHS)


def make_root(directory, files=FILES):
    """Copy the shipped files into a tree of the same layout, or skip without them."""
    for relative in files:
        source = SHIPPED / relative
        if not source.is_file():
            pytest.skip(f"requires the shipped logic file {relative}")
        target = Path(directory) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return Path(directory)


# Modules whose absence means "no generator here". Any other import failure is raised.
OPTIONAL = {"tensilelite", "rocisa", "yaml", "joblib"}


def generator_available():
    try:
        import tensilelite.Kintsugi.logic_loader  # noqa: F401
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] in OPTIONAL:
            return False
        raise
    return True


needs_generator = pytest.mark.skipif(
    not generator_available(), reason="requires TensileLite's library loader"
)

# A record that hipblaslt-bench wrote. The fake bench gives each field it writes the same JSON type.
BENCH_RECORD = Path(__file__).parent / "fixtures" / "bench" / "baseline.json"
FAKE_BENCH = """#!{python}
# A stand-in for hipblaslt-bench: one record per kernel listed in the sweep file, no GPU.
import json, sys
SWEEP = {sweep!r}
config = json.load(open(SWEEP))
with open(SWEEP + ".calls", "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
out = option("--output_json")
m = int(option("-m"))
with open(out, "w") as stream:
    for record in config["records"]:
        if record.get("only_m") not in (None, m):
            continue
        if "line" in record:  # a line as it is: a record cut short, or an empty line
            stream.write(record["line"] + "\\n")
            continue
        row = {{
            "schema": record.get("schema", "hipblaslt-bench/1"),
            "status": record.get("status", "ok"),
            "message": "",
            "problem": {{
                "m": int(option("-m")), "n": int(option("-n")), "k": int(option("-k")),
                "batch_count": int(option("--batch_count", 1)),
                "transA": option("--transA", "N"), "transB": option("--transB", "N"),
            }},
            "device": {{"name": "fake", "gcnArchName": record.get("arch", "gfx942:sramecc+:xnack-"),
                        "CUs": record.get("cus", 304)}},
            "solution": {{"index": record["index"], "uid": record.get("uid", "0u0"),
                          "name": record.get("name", ""), "kernel_name": record.get("kernel_name", "")}},
            "timing": {{"us": record["us"], "gflops": 1.0,
                        "use_gpu_timer": int("--use_gpu_timer" in sys.argv)}},
            "validation": {{"failures": record.get("failures", 0)}},
        }}
        if "--adaptive" in sys.argv:  # the bench writes a timing's status with this option only
            row["timing"]["status"] = record.get("timing_status", "converged")
        row["problem"].update(record.get("problem", {{}}))
        if "timing" in record:  # a record without a timing, or without a usable one
            row["timing"] = record["timing"]
        stream.write(json.dumps(row) + "\\n")
sys.exit(config.get("exit", 0))
"""


def fake_bench(directory, records, exit_code=0):
    """An executable fake bench and the file that feeds it these records."""
    directory = Path(directory)
    script = directory / "fake-hipblaslt-bench"
    sweep = directory / "sweep.json"
    sweep.write_text(json.dumps({"records": records, "exit": exit_code}), encoding="utf-8")
    script.write_text(FAKE_BENCH.format(python=sys.executable, sweep=str(sweep)), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script, sweep


def calls(sweep):
    path = Path(str(sweep) + ".calls")
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def fake_gpu(monkeypatch, tmp_path, ids=("0",)):
    """Pretend these GPU IDs are visible, with locks in a private directory. No GPU is used."""
    from .. import scheduler

    locks = tmp_path / "gpu-locks"
    locks.mkdir(mode=0o700, exist_ok=True)

    def detect(requested=None):
        visible = list(ids)
        if requested is not None and requested not in visible:
            raise ValueError(f"unknown GPU ID {requested!r}; valid IDs: {', '.join(visible)}")
        return [scheduler.Device(requested or visible[0])] if visible else []

    monkeypatch.setattr(scheduler, "detect_devices", detect)
    monkeypatch.setattr(scheduler, "_default_lock_dir", lambda: locks)


def isolate_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("KINTSUGI_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("KINTSUGI_LOGIC_ROOT", "KINTSUGI_BENCH"):
        monkeypatch.delenv(name, raising=False)


def cpu_environment():
    """The caller's environment without its Kintsugi settings, and with every GPU masked."""
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("KINTSUGI_")
    }
    environment.update(
        HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1"
    )
    return environment
