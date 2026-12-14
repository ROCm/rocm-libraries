# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import re
from collections import deque
from pathlib import Path

import pytest
import yaml
from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_CONFIG = (
    Path(__file__).parent
    / "characterization/_codegen/data/test_data/_designed/gfx950/cms_16bit_pack_wait.yaml"
)
_LOOP = re.compile(
    r"^label_LoopBeginL_([01]):\n(.*?)^s_cbranch_scc0 label_LoopBeginL_\1\b", re.M | re.S
)
_VGPR = re.compile(r"\bv(?:\[([^\]]+)\]|(\d+)\b)")


def _register_index(expression, symbols):
    return sum(int(term) if term.isdecimal() else symbols[term] for term in expression.split("+"))


def _vgprs(operands, symbols):
    registers = set()
    for expression, number in _VGPR.findall(operands):
        if number:
            registers.add(int(number))
        else:
            indices = [_register_index(term, symbols) for term in expression.split(":")]
            registers.update(range(indices[0], indices[-1] + 1))
    return registers


@pytest.mark.parametrize("dtype,transpose", [("B", False), ("B", True), ("H", False)])
def test_cms_waits_for_main_loop_lds_operands(tmp_path, dtype, transpose):
    config = yaml.safe_load(_CONFIG.read_text())
    problem, params = config["BenchmarkProblems"][0]
    problem.update(DataType=dtype, DestDataType=dtype, TransposeA=transpose, TransposeB=transpose)
    if transpose:
        for option in params["ForkParameters"]:
            if "LdsPadA" in option:
                option["LdsPadA"] = [16]
            if "LdsPadB" in option:
                option["LdsPadB"] = [0]

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    result = emit_kernels_from_config(path, limit=1, arch="gfx950")
    ((_, assembly, error),) = result
    assert error == 0
    loops = list(_LOOP.finditer(assembly))
    assert [loop[1] for loop in loops] == ["0", "1"]

    for loop in loops:
        symbols = {}
        definitions = re.findall(
            r"^\.set (vgpr\w+), (\w+(?:\+\d+)*)", assembly[: loop.start()], re.M
        )
        for name, value in definitions:
            symbols[name] = _register_index(value, symbols)
        pending = deque(maxlen=15)
        saw_pack = False
        instructions = loop[2].splitlines()
        # The second trip checks operands carried across the back edge.
        for line in instructions + instructions:
            opcode, _, operands = line.partition("//")[0].strip().partition(" ")
            if opcode.startswith("ds_"):
                destination = operands.split(",", 1)[0] if opcode.startswith("ds_read") else ""
                pending.append(_vgprs(destination, symbols))
            elif opcode == "s_waitcnt":
                wait = re.search(r"lgkmcnt\((\d+)\)", operands)
                if wait:
                    count = int(wait[1])
                elif operands.strip() == "0":
                    count = 0
                else:
                    continue
                while len(pending) > count:
                    pending.popleft()
            elif opcode == "v_perm_b32" or opcode.startswith("v_mfma"):
                saw_pack |= opcode == "v_perm_b32"
                sources = _vgprs(operands.split(",", 1)[1], symbols)
                assert all(sources.isdisjoint(result) for result in pending), line
        assert saw_pack
