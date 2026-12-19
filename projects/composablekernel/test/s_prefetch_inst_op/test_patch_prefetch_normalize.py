#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""script/patch_prefetch_offset.py --normalize on fat objects made up here: no compiler, no GPU."""

import importlib.util
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "script" / "patch_prefetch_offset.py"
spec = importlib.util.spec_from_file_location("patch_prefetch_offset", SCRIPT)
ppo = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ppo
spec.loader.exec_module(ppo)

LINE = ppo.CACHELINE_SIZE
TEXT_VA = 0x1000
NOP = struct.pack("<II", ppo.S_NOP_ENCODING, ppo.S_NOP_ENCODING)
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def request(pc_next, start, lines):
    """The two words of a request for *lines* lines from *start*, pc_next = its end address."""
    return struct.pack(
        "<II",
        ppo.S_PREFETCH_INST_PC_REL_DW0 | ((lines - 1) << ppo.KLENGTH_SHIFT),
        0xF8000000 | ((start - pc_next) & ppo.KOFFSET_MASK),
    )


def decode(words):
    """(start, lines) of the request in the 8 bytes *words* that ends at pc_next = 0."""
    dw0, dw1 = struct.unpack("<II", words)
    off = dw1 & ppo.KOFFSET_MASK
    if off & 0x800000:
        off -= 0x1000000
    return off, ((dw0 & ppo.KLENGTH_MASK) >> ppo.KLENGTH_SHIFT) + 1


def gpu_elf(text, funcs, text_name=b".text"):
    """A little-endian ELF64 with *text* at TEXT_VA and STT_FUNC symbols *funcs* = [(va, size)]."""
    shstr = b"\0" + text_name + b"\0.symtab\0.shstrtab\0"
    names = (1, 1 + len(text_name) + 1, 1 + len(text_name) + 1 + len(".symtab") + 1)
    symtab = b"\0" * 24 + b"".join(
        struct.pack("<IBBHQQ", 0, 0x12, 0, 1, va, size) for va, size in funcs
    )
    text_off = 64
    sym_off = text_off + len(text)
    str_off = sym_off + len(symtab)
    sh_off = str_off + len(shstr)

    def shdr(name, sh_type, addr, off, size, entsize=0):
        return struct.pack("<IIQQQQIIQQ", name, sh_type, 0, addr, off, size, 0, 0, 4, entsize)

    sections = (
        b"\0" * 64
        + shdr(names[0], 1, TEXT_VA, text_off, len(text))
        + shdr(names[1], 2, 0, sym_off, len(symtab), 24)
        + shdr(names[2], 3, 0, str_off, len(shstr))
    )
    ehdr = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9
    ehdr += struct.pack("<HHIQQQIHHHHHH", 3, 224, 1, 0, 0, sh_off, 0, 64, 0, 0, 64, 4, 3)
    return ehdr + text + symtab + shstr + sections


def fat_object(elf, lead=40):
    """A file with one offload bundle that holds *elf* as its gfx1250 entry."""
    triple = b"hip-amdgcn-amd-amdhsa--gfx1250"
    header = BUNDLE_MAGIC + struct.pack("<Q", 1)
    off = (len(header) + 24 + len(triple) + 7) & ~7
    header += struct.pack("<QQQ", off, len(elf), len(triple)) + triple
    return b"\xcc" * lead + header.ljust(off, b"\0") + elf


class NormalizeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, data, name="a.o"):
        path = Path(self.dir.name) / name
        path.write_bytes(data)
        # an mtime that a float of seconds cannot hold
        os.utime(path, ns=(1_700_000_000_123_456_789, 1_700_000_000_987_654_321))
        return path

    def text_of(self, path, size):
        data = path.read_bytes()
        elf = data.index(b"\x7fELF")
        return data[elf + 64 : elf + 64 + size]

    def one_function(self, func_size, requests):
        """A function at TEXT_VA of func_size bytes; requests = [(offset in it, start, lines)]."""
        text = bytearray(b"\0" * func_size)
        for at, start, lines in requests:
            text[at : at + 8] = request(TEXT_VA + at + 8, start, lines)
        return bytes(text)

    def test_cut_at_function_end(self):
        # 0x900 bytes of code: a request for 32 lines from an address inside line 1
        size = 0x900
        text = self.one_function(size, [(0x10, TEXT_VA + 0xA4, 32)])
        path = self.write(fat_object(gpu_elf(text, [(TEXT_VA, size)])))
        self.assertEqual(ppo.normalize_requests(path, False), (1, 1, 0))
        off, lines = decode(self.text_of(path, size)[0x10:0x18])
        start = TEXT_VA + 0x18 + off
        self.assertEqual(start, TEXT_VA + 0x80)  # aligned down to its line
        self.assertEqual(start + lines * LINE, TEXT_VA + size)  # ends with the function

    def test_request_behind_the_function_becomes_nops(self):
        size = 0x400
        text = self.one_function(size, [(0x20, TEXT_VA + 0x1000, 32)])
        path = self.write(fat_object(gpu_elf(text, [(TEXT_VA, size)])))
        self.assertEqual(ppo.normalize_requests(path, False), (1, 1, 1))
        self.assertEqual(self.text_of(path, size)[0x20:0x28], NOP)

    def test_request_inside_is_left_alone(self):
        size = 0x1000
        text = self.one_function(size, [(0x8, TEXT_VA + 0x100, 4)])
        path = self.write(fat_object(gpu_elf(text, [(TEXT_VA, size)])))
        before = path.read_bytes()
        self.assertEqual(ppo.normalize_requests(path, False), (1, 0, 0))
        self.assertEqual(path.read_bytes(), before)

    def test_second_run_rewrites_nothing_and_mtime_is_kept(self):
        size = 0x900
        text = self.one_function(size, [(0x10, TEXT_VA + 0xA4, 32), (0x40, TEXT_VA + 0x2000, 8)])
        path = self.write(fat_object(gpu_elf(text, [(TEXT_VA, size)])))
        mtime = path.stat().st_mtime_ns
        self.assertEqual(ppo.normalize_requests(path, False), (2, 2, 1))
        self.assertEqual(path.stat().st_mtime_ns, mtime)
        after = path.read_bytes()
        self.assertEqual(ppo.normalize_requests(path, False), (1, 0, 0))
        self.assertEqual(path.read_bytes(), after)
        self.assertEqual(list(Path(self.dir.name).iterdir()), [path])  # no temporary left

    def test_dry_run_writes_nothing(self):
        size = 0x900
        text = self.one_function(size, [(0x10, TEXT_VA + 0xA4, 32)])
        path = self.write(fat_object(gpu_elf(text, [(TEXT_VA, size)])))
        before = path.read_bytes()
        self.assertEqual(ppo.normalize_requests(path, True), (1, 1, 0))
        self.assertEqual(path.read_bytes(), before)

    def test_every_bundle_of_a_file(self):
        size = 0x400
        text = self.one_function(size, [(0x20, TEXT_VA + 0x1000, 32)])
        one = fat_object(gpu_elf(text, [(TEXT_VA, size)]))
        path = self.write(one + one + one)
        self.assertEqual(ppo.normalize_requests(path, False), (3, 3, 3))

    def test_length_field_has_five_bits(self):
        dw0 = ppo.S_PREFETCH_INST_PC_REL_DW0
        self.assertTrue(ppo._is_request(dw0 | (31 << ppo.KLENGTH_SHIFT), 0xF8000000))
        self.assertFalse(ppo._is_request(dw0 | (1 << 11), 0xF8000000))
        self.assertFalse(ppo._is_request(dw0 | (1 << 12), 0xF8000000))

    def assert_refused(self, data, message):
        path = self.write(data)
        with self.assertRaisesRegex(ValueError, message):
            ppo.normalize_requests(path, False)
        self.assertEqual(path.read_bytes(), data)

    def test_request_outside_every_sized_function(self):
        size = 0x400
        text = self.one_function(size, [(0x20, TEXT_VA + 0x1000, 32)])
        self.assert_refused(fat_object(gpu_elf(text, [(TEXT_VA, 0)])), "no function symbol")
        self.assert_refused(fat_object(gpu_elf(text, [(TEXT_VA, 0x20)])), "no function symbol")
        self.assert_refused(fat_object(gpu_elf(text, [])), "no function symbol")

    def test_gpu_entry_that_is_no_elf(self):
        elf = gpu_elf(self.one_function(0x400, []), [(TEXT_VA, 0x400)])
        self.assert_refused(fat_object(b"BC\xc0\xde" + elf[4:]), "not an ELF")

    def test_elf_without_text(self):
        elf = gpu_elf(self.one_function(0x400, []), [(TEXT_VA, 0x400)], text_name=b".data")
        self.assert_refused(fat_object(elf), "no .text")

    def test_compressed_bundle(self):
        ccob = b"CCOB" + struct.pack("<HHI", 3, 1, 64) + b"\0" * 64
        self.assert_refused(b"\0" * 4096 + ccob, "compressed offload bundle")

    def test_file_without_gpu_code(self):
        path = self.write(b"\x7fELF" + b"\0" * 512 + b"CCOB plain text")
        self.assertEqual(ppo.normalize_requests(path, False), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
