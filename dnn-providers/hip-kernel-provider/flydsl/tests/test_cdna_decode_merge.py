# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compile and ISA regression tests for CDNA split-KV decode merge with V_FOLLOWS_QK.

``flash_attn_generic_merge_kernel`` creates ``o_rsrc`` with ``max_size=True``
(``num_records = 0xFFFFFFFF``). ``buffer_ops.buffer_store(..., mask=...)`` encodes
masked lanes with byte offset ``0x7FFFFFFF`` (``v_bfrev_b32(-2)``), which still passes
hardware bounds checking against ``0xFFFFFFFF`` and writes 2 bytes to ``O + 2 GiB - 1``
(``HSA_STATUS_ERROR_MEMORY_FAULT`` or silent out-of-bounds memory corruption whenever
``head_dim_v < 64``, e.g., ``D=16, Sq=8, Skv=4096`` on ``d64_qkm1`` decode).

The merge store must therefore guard columns ``d < dv_rt`` with an EXEC-masked branch
(``_if_then`` / ``s_and_saveexec``) rather than ``buffer_store(..., mask=...)``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_FLYDSL_DIR = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("arch", ["gfx942", "gfx90a", "gfx950"])
def test_d64_qkm1_decode_merge_uses_exec_mask_not_sentinel_offset(arch: str) -> None:
    """Compile shipped d64_qkm1 decode objects and assert safe EXEC-masked O stores."""
    pytest.importorskip("flydsl")
    script = f"""
import os, re, shutil, subprocess, tempfile
from generators import _flydsl_env as env
from generators import _sdpa_cdna_build as cdna_build
from generators._codeobject import hkp_pack_module
from generators._instances import instances_for

env.prepare({arch!r})

objdump = (
    shutil.which("llvm-objdump")
    or (
        os.path.join(os.environ["LLVM_BIN"], "llvm-objdump")
        if os.environ.get("LLVM_BIN")
        else "/opt/rocm/llvm/bin/llvm-objdump"
    )
)
qkm1 = [
    inst
    for inst in instances_for("sdpa_cdna_decode", {arch!r})
    if inst.knobs["head_dim"] == 64
    and inst.knobs["head_dim_v"] == 64
    and inst.knobs.get("qk_mask", 0) == 1
]
assert len(qkm1) == 4, f"expected 4 d64_qkm1 decode instances on {arch!r}, got {{len(qkm1)}}"

hkp = hkp_pack_module()
for inst in qkm1:
    built = cdna_build._as_built("sdpa_cdna_decode", inst)
    blob = cdna_build._build_one(built, {arch!r})
    doc = hkp._metadata_document(hkp.amdgcn_object(blob, inst.name), inst.name)
    kernels = {{
        kk[".symbol"].removesuffix(".kd"): kk for kk in doc["amdhsa.kernels"]
    }}
    merge_sym = next(s for s in kernels if "merge_kernel" in s)
    for sym, kmeta in kernels.items():
        assert int(kmeta.get(".vgpr_spill_count", 0)) == 0, f"{{inst.name}} {{sym}} VGPR spill"
        assert int(kmeta.get(".sgpr_spill_count", 0)) == 0, f"{{inst.name}} {{sym}} SGPR spill"

    with tempfile.NamedTemporaryFile(suffix=".hsaco") as f:
        f.write(blob)
        f.flush()
        dis = subprocess.check_output(
            [objdump, "-d", f"--disassemble-symbols={{merge_sym}}", f.name],
            text=True,
        )

    assert merge_sym in dis, f"{{inst.name}}: failed to disassemble {{merge_sym}}"
    # No 0x7FFFFFFF mask-sentinel offset (emitted as v_bfrev_b32 ..., -2 or literal 0x7fffffff).
    assert not re.search(r"\\bv_bfrev_b32\\b.*-2\\b", dis), (
        f"{{inst.name}}: merge kernel still emits 0x7FFFFFFF mask sentinel via v_bfrev_b32(-2)"
    )
    assert not re.search(r"0x7fffffff\\b", dis, re.IGNORECASE), (
        f"{{inst.name}}: merge kernel still emits literal 0x7FFFFFFF mask sentinel"
    )
    # Must unpack runtime dv_rt from varlen_flags[31:16] via unsigned shift and clamp dv_rt <= HEAD_DIM_V.
    assert re.search(r"\\bs_lshr_b32\\b.*,\\s*16\\b", dis), (
        f"{{inst.name}}: merge kernel missing unsigned s_lshr_b32 varlen_flags >> 16 dv_rt unpack"
    )
    assert not re.search(r"\\bs_ashr_i32\\b.*,\\s*16\\b", dis), (
        f"{{inst.name}}: merge kernel must not use signed s_ashr_i32 for varlen_flags >> 16"
    )
    assert re.search(r"\\bs_min_[ui]32\\b.*,\\s*64\\b", dis), (
        f"{{inst.name}}: merge kernel missing upper clamp on dv_rt <= HEAD_DIM_V (64)"
    )
    store_shorts = re.findall(r"\\bbuffer_store_short\\b", dis)
    assert len(store_shorts) >= 1, f"{{inst.name}}: expected O buffer_store_short in merge kernel"
    saveexecs = re.findall(r"\\bs_and_saveexec_b64\\b", dis)
    # At least one EXEC guard for O column width (d < dv_rt) plus one for tid == 0 LSE store.
    assert len(saveexecs) >= 2, (
        f"{{inst.name}}: expected >=2 s_and_saveexec_b64 (d < dv_rt O store + tid == 0 LSE), "
        f"got {{len(saveexecs)}}"
    )
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_FLYDSL_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        res.returncode == 0
    ), f"d64_qkm1 decode merge ISA check failed for {arch}:\n{res.stderr}\n{res.stdout}"
