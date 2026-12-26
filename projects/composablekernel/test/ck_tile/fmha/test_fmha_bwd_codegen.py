#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
Codegen tests for the per-architecture FMHA-backward pipeline selection.

Drives the *real* `generate.py` -- the same entry point CMake invokes at
configure time -- and inspects the `BlockFmhaBwdPipelineProblem` template
arguments it emits.

Decode pipeline selection is carried per instance by the codegen rather than by
a global macro, so that gfx950's decode tiles do not land in a pipeline built on
TDM, an instruction only gfx12 has. These tests hold that contract:

1. Every gfx950 decode instance opts *out* of the TDM decode pipeline.
2. Every gfx1250 decode instance opts *in*.
3. The two trailing flags are emitted in the order the problem template
   declares them.
4. Decode dispatch entries carry their seqlen and grid guards, and every one
   has a later entry that takes the calls the grid guard turns away.

Point 3 matters because both flags are `bool` with a default: swapping them
compiles cleanly and silently selects the wrong pipeline, which is exactly the
failure these tests exist to catch.

Pure Python -- no GPU and no HIP toolchain required, only the codegen step.
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


# --------------------------------------------------------------------------- #
# Locate the fmha example directory (holds generate.py + codegen/) and the
# header that declares the problem template.
# --------------------------------------------------------------------------- #

_HERE = os.path.dirname(os.path.abspath(__file__))
_CK_ROOT = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))
_FMHA_EX = os.path.join(_CK_ROOT, "example", "ck_tile", "01_fmha")
_GENERATE_PY = os.path.join(_FMHA_EX, "generate.py")
_PROBLEM_HPP = os.path.join(
    _CK_ROOT,
    "include",
    "ck_tile",
    "ops",
    "fmha",
    "pipeline",
    "block_fmha_bwd_pipeline_problem.hpp",
)

# A decode instance is one built from a tile with a non-zero max_seq_q, which
# the generated file name records as `_maxq<N>_`.
_DECODE_RE = re.compile(r"_maxq(\d+)_")

# `... , <Traits>, <kUseTdmKRKTR>, <kUseTdmDecode>>;` closes the problem alias.
_PROBLEM_TAIL_RE = re.compile(
    r"BlockFmhaBwdPipelineProblem<.*?"
    r"fmha_bwd_trait_\d+,\s*(true|false),\s*(true|false)>\s*;",
    re.DOTALL,
)


def _run_generate(target, output_dir, optdim="64,128"):
    """Invoke the real generate.py for one architecture."""
    cmd = [
        sys.executable,
        _GENERATE_PY,
        "--targets",
        target,
        "--api",
        "bwd",
        "--receipt",
        "3",
        "--optdim",
        optdim,
        "--output_dir",
        str(output_dir),
    ]
    return subprocess.run(cmd, cwd=_FMHA_EX, capture_output=True, text=True)


def _decode_instances(output_dir):
    """Map {generated .cpp name -> (kUseTdmKRKTR, kUseTdmDecode)} for decode tiles."""
    found = {}
    for root, _dirs, files in os.walk(output_dir):
        for name in files:
            if not name.endswith(".cpp"):
                continue
            m = _DECODE_RE.search(name)
            if not m or int(m.group(1)) == 0:
                continue  # maxq0 is a non-decode tile
            text = Path(os.path.join(root, name)).read_text()
            tail = _PROBLEM_TAIL_RE.search(text)
            if tail:
                found[name] = (tail.group(1) == "true", tail.group(2) == "true")
    return found


class TestFmhaBwdDecodeDispatchCodegen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(_GENERATE_PY):
            raise unittest.SkipTest(f"generate.py not found at {_GENERATE_PY}")

    def _generate(self, target):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        res = _run_generate(target, tmp.name)
        self.assertEqual(
            res.returncode,
            0,
            msg=(
                f"generate.py failed for {target}.\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            ),
        )
        instances = _decode_instances(tmp.name)
        self.assertTrue(
            instances,
            msg=(
                f"no decode instances generated for {target}; the tile table or "
                "the generated file naming changed and this test no longer "
                "inspects what it thinks it does"
            ),
        )
        return instances

    def test_gfx950_decode_stays_off_the_tdm_pipeline(self):
        """gfx950 has no TDM; its decode tiles must not opt into that pipeline."""
        offenders = {
            name: flags
            for name, flags in self._generate("gfx950").items()
            if flags[1]  # kUseTdmDecode
        }
        self.assertEqual(
            offenders,
            {},
            msg=(
                "gfx950 decode instances opted into the TDM decode pipeline. "
                "That pipeline issues tensor loads gfx950 does not have.\n"
                f"Offending instances: {sorted(offenders)}"
            ),
        )

    def test_gfx1250_decode_takes_the_tdm_pipeline(self):
        """gfx1250 decode tiles are the ones the TDM pipeline was written for."""
        instances = self._generate("gfx1250")
        missing = {name: flags for name, flags in instances.items() if not flags[1]}
        self.assertEqual(
            missing,
            {},
            msg=(
                "gfx1250 decode instances did not opt into the TDM decode "
                "pipeline, so they fall back to the plain one, which has no "
                f"gfx12 form.\nInstances: {sorted(missing)}"
            ),
        )

    def test_trailing_flag_order_matches_the_problem_template(self):
        """
        Both flags are defaulted bools, so emitting them in the wrong order
        compiles and silently picks the wrong pipeline. Pin the order against
        the template declaration rather than against a literal.
        """
        self.assertTrue(
            os.path.isfile(_PROBLEM_HPP),
            msg=f"problem header not found at {_PROBLEM_HPP}",
        )
        decl = Path(_PROBLEM_HPP).read_text()
        order = re.findall(r"bool\s+(kUseTdm\w*)_\s*=\s*false", decl)
        self.assertEqual(
            order,
            ["kUseTdmKRKTR", "kUseTdmDecode"],
            msg=(
                "the trailing template parameters of BlockFmhaBwdPipelineProblem "
                f"changed; codegen emits them positionally. Found: {order}"
            ),
        )

        # A gfx1250 decode instance exercises both flags with different values,
        # so a swap would show up here.
        instances = self._generate("gfx1250")
        for name, (krktr, decode) in instances.items():
            self.assertFalse(
                krktr,
                msg=(
                    f"{name} is a decode instance and must not also select the "
                    "non-decode TdmKRKTR pipeline; the two flags look swapped"
                ),
            )
            self.assertTrue(decode, msg=f"{name} lost its TDM decode flag")

    def _decode_dispatch_boundaries(self, factory_name, limits, grid_guard, grids):
        """`grids` lists (CUs, seqlen_k, smallest grid that takes decode, extra (grid, expected))."""
        sys.path.insert(0, _FMHA_EX)
        self.addCleanup(sys.path.remove, _FMHA_EX)
        from codegen.ops import fmha_bwd

        factory = getattr(fmha_bwd, factory_name)
        tiles = [
            tile
            for tile in factory.get_dq_dk_dv_tiles("fp16", "t")
            if tile.max_seq_q != 0
        ]
        self.assertEqual({tile.F_bhdq: tile.seq_q_limit for tile in tiles}, limits)
        for tile in tiles:
            limit = limits[tile.F_bhdq]
            for mode in ("batch", "group"):
                trait = fmha_bwd.FmhaBwdApiTrait(
                    factory.arch,
                    0,
                    tile.F_bhdq,
                    "fp16",
                    mode,
                    tile,
                    "no",
                    "no",
                    "f",
                    "dropout",
                    "t",
                    0,
                    0,
                    "f",
                    "simplified",
                    "t",
                )
                prefix = "max_" if mode == "group" else ""
                self.assertEqual(
                    trait.max_seq_q_cond,
                    f" && (t.{prefix}seqlen_q <= {limit}) && "
                    + grid_guard.format(prefix=prefix),
                )
                expression = (
                    trait.max_seq_q_cond.removeprefix(" && ")
                    .replace("&&", "and")
                    .replace("static_cast<long long>(ck_tile::get_num_cus())", "cus")
                    .replace("ck_tile::", "")
                    .replace("LL", "")
                )
                for cus, seqlen_k, threshold, grid_cases in grids:
                    for query_length, grid, matches in (
                        (limit - 1, threshold, True),
                        (limit, threshold, True),
                        (limit + 1, threshold, False),
                        *((limit, g, m) for g, m in grid_cases),
                    ):
                        traits = SimpleNamespace(
                            seqlen_q=query_length
                            if mode == "batch"
                            else query_length * grid,
                            max_seqlen_q=query_length,
                            seqlen_k=seqlen_k,
                            max_seqlen_k=seqlen_k,
                            batch=grid,
                            nhead_q=1,
                        )
                        with self.subTest(
                            head_dim=tile.F_bhdq,
                            mode=mode,
                            cus=cus,
                            seqlen_k=seqlen_k,
                            query_length=query_length,
                            grid=grid,
                        ):
                            self.assertEqual(
                                eval(
                                    expression,
                                    {"__builtins__": {}},
                                    {"t": traits, "cus": cus, "min": min, "max": max},
                                ),
                                matches,
                            )

    def test_gfx1250_decode_dispatch_boundaries(self):
        self._decode_dispatch_boundaries(
            "KernelComponentFactoryGfx125",
            {64: 32, 128: 32},
            "(t.batch * t.nhead_q >= 768)",
            [(256, 1024, 768, ((767, False), (769, True)))],
        )

    def test_gfx950_decode_dispatch_boundaries(self):
        """gfx950 decode needs 2.75 workgroups per CU from seqlen_k 768, ramping down to none at 128."""
        self._decode_dispatch_boundaries(
            "KernelComponentFactoryGfx950",
            {64: 32, 128: 16},
            "(2560LL * t.batch * t.nhead_q >= 11LL * "
            "static_cast<long long>(ck_tile::get_num_cus()) * "
            "ck_tile::min(ck_tile::max(t.{prefix}seqlen_k - 128, 0), 640))",
            [
                (256, 4096, 704, ((703, False), (705, True))),
                (256, 768, 704, ((703, False),)),
                (256, 448, 352, ((351, False), (353, True))),
                (256, 129, 2, ((1, False),)),
                (256, 128, 1, ()),
                (32, 4096, 88, ((87, False), (89, True))),
                (0, 4096, 1, ()),  # CU query failed: decode as before
            ],
        )


def _decode_entries_without_fallback(traits):
    """Decode entries of one API bucket that no later entry can take over below the grid guard."""
    from codegen.ops.fmha_bwd import FmhaBwdApiPool

    def accepts(fallback, decode):
        if fallback.spad1d == "f" and decode.spad1d == "t":
            return False
        return all(
            f == d or f == 1 or (f == 8 and d == 0)
            for f, d in ((fallback.dpad, decode.dpad), (fallback.dvpad, decode.dvpad))
        )

    def key(t):
        return (t.mode, t.mask, t.bias, t.dbias, t.dropout, t.deterministic)

    ordered = sorted(traits, key=FmhaBwdApiPool.max_seq_q_sort_key)
    missing = []
    for i, decode in enumerate(ordered):
        tile = decode.tile
        if not (
            tile.max_seq_q or tile.dispatch_min_grid or tile.dispatch_min_grid_per_cu
        ):
            continue
        if not any(
            not g.tile.dispatch_min_grid
            and not g.tile.dispatch_min_grid_per_cu
            and (g.tile.seq_q_limit == 0 or g.tile.seq_q_limit >= tile.seq_q_limit)
            and g.tile.dispatch_max_seq_k == 0
            and g.extra_cond == ""
            and key(g) == key(decode)
            and accepts(g, decode)
            for g in ordered[i + 1 :]
        ):
            missing.append(decode.dq_dk_dv_kernel.name)
    return missing


class TestFmhaBwdDecodeFallback(unittest.TestCase):
    """A call the grid guard turns away must still find a kernel later in the same bucket."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, _FMHA_EX)
        from codegen.ops.fmha_bwd import get_bwd_blobs

        cls.pools = {
            (target, receipt): get_bwd_blobs([target], "", receipt, "simplified", [-1])[
                0
            ]
            for target in ("gfx950", "gfx1250")
            for receipt in (2, 3, 4)
        }
        sys.path.remove(_FMHA_EX)

    @staticmethod
    def _buckets(pool):
        for by_dtype in pool.dq_dk_dv_pool.values():
            for by_hdim in by_dtype.values():
                yield from by_hdim.values()

    @staticmethod
    def _is_decode(trait):
        return trait.tile.max_seq_q != 0

    def test_every_decode_entry_has_a_fallback(self):
        for (target, receipt), pool in self.pools.items():
            with self.subTest(target=target, receipt=receipt):
                buckets = list(self._buckets(pool))
                self.assertTrue(any(self._is_decode(t) for b in buckets for t in b))
                missing = [
                    m for b in buckets for m in _decode_entries_without_fallback(b)
                ]
                self.assertEqual(missing, [])

    def test_check_reports_a_bucket_without_generic_entries(self):
        pool = self.pools[("gfx950", 3)]
        bucket = next(b for b in self._buckets(pool) if any(map(self._is_decode, b)))
        decode_only = [t for t in bucket if self._is_decode(t)]
        self.assertEqual(
            len(_decode_entries_without_fallback(decode_only)), len(decode_only)
        )


if __name__ == "__main__":
    unittest.main()
