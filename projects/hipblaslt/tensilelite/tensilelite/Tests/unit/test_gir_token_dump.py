# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The memory-token stream dump: what every later step of the token migration is compared with."""

import os

from rocisa.code import Module
from rocisa.container import DSModifiers, MemTokenData, vgpr
from rocisa.instruction import DSLoadB64, DSStoreB32, SBarrier, SNop

from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.Components.GirFrame.TokenDump import (parseTokenDump, renderTokenDump, tokenDumpPath,
                                                        tokenRecords, writeTokenDump)


def _body():
    """A kernel body: a tokened read and an untokened write in a nested loop module, a tokened
    barrier at the top level, and an untokened scalar instruction that names no LDS."""
    body = Module("kernel body")
    loop = Module("loop body")
    read = DSLoadB64(dst=vgpr(0, 2), src=vgpr(2), ds=DSModifiers(offset=0), comment="")
    read.setMemToken(MemTokenData([1]))
    loop.add(read)
    loop.add(DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment=""))
    body.add(loop)
    barrier = SBarrier(comment="")
    barrier.setMemToken(MemTokenData([0, 2]))
    body.add(barrier)
    body.add(SNop(0, ""))
    return body


def test_records_list_every_lds_instruction_and_every_tokened_one_in_program_order():
    assert tokenRecords(_body()) == [
        (("loop body",), "DSLoadB64", True, (1,)),
        (("loop body",), "DSStoreB32", True, None),
        ((), "SBarrier", False, (0, 2)),
    ]


def test_records_can_come_from_another_source_than_the_token():
    named = {"DSStoreB32": (3,), "SNop": ()}
    assert tokenRecords(_body(), lambda inst: named.get(type(inst).__name__)) == [
        (("loop body",), "DSLoadB64", True, None),
        (("loop body",), "DSStoreB32", True, (3,)),
        ((), "SNop", False, ()),
    ]


def test_rendered_dump_counts_the_lds_instructions_without_a_token():
    assert renderTokenDump(tokenRecords(_body()), "k") == (
        "gir-memtoken-dump kernel=k\n"
        "item idx=0 module=loop_body type=DSLoadB64 lds=1 tokens=1\n"
        "item idx=1 module=loop_body type=DSStoreB32 lds=1 tokens=-\n"
        "item idx=2 module=- type=SBarrier lds=0 tokens=0,2\n"
        "stat items=3 untokened_lds=1\n")


def test_parsed_dump_gives_back_the_records():
    empty = Module("kernel body")
    barrier = SBarrier(comment="")
    barrier.setMemToken(MemTokenData([]))
    empty.add(barrier)
    assert parseTokenDump(renderTokenDump(tokenRecords(_body()) + tokenRecords(empty))) == [
        ("loop_body", "DSLoadB64", True, (1,)),
        ("loop_body", "DSStoreB32", True, None),
        ("-", "SBarrier", False, (0, 2)),
        ("-", "SBarrier", False, ()),
    ]


def test_dump_is_off_unless_a_directory_is_set(monkeypatch):
    monkeypatch.setitem(globalParameters, "StinkyTofuMemTokenDumpDir", "")
    assert tokenDumpPath({}, False) is None


def test_written_dump_is_named_after_the_kernel_and_replaces_an_earlier_one(tmp_path):
    path = os.path.join(str(tmp_path), "Cijk_example.tokens")
    with open(path, "w", encoding="utf-8") as stale:
        stale.write("stale\n")
    writeTokenDump(path, _body())
    with open(path, encoding="utf-8") as dump:
        text = dump.read()
    assert text.startswith("gir-memtoken-dump kernel=Cijk_example\n")
    assert "stale" not in text
