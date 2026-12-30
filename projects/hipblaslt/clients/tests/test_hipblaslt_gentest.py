# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only tests: python -m unittest discover -s clients/tests -p 'test_hipblaslt_gentest.py'."""

import ctypes
import io
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hipblaslt_gentest as gentest


class CharArrayBytesTests(unittest.TestCase):
    FIELD = ctypes.c_char * 32

    def test_value_that_fits_round_trips(self):
        data = gentest.char_array_bytes("gpu_arch", "9(0a|42|50)|1250", self.FIELD)
        self.assertEqual(data, b"9(0a|42|50)|1250")
        self.assertEqual(self.FIELD(*data).value, b"9(0a|42|50)|1250")

    def test_longest_terminated_value_is_accepted(self):
        value = "x" * 31
        self.assertEqual(gentest.char_array_bytes("gpu_arch", value, self.FIELD), value.encode())

    def test_value_that_fills_the_array_is_rejected(self):
        # ctypes would store all 32 bytes with no terminator.
        with self.assertRaises(SystemExit) as ctx:
            gentest.char_array_bytes("gpu_arch", "x" * 32, self.FIELD)
        self.assertIn("gpu_arch", str(ctx.exception.code))
        self.assertIn("at most 31", str(ctx.exception.code))

    def test_longer_value_is_rejected(self):
        with self.assertRaises(SystemExit):
            gentest.char_array_bytes("gpu_arch_exclude", "x" * 40, self.FIELD)


class UnknownTestArgumentTests(unittest.TestCase):
    def setUp(self):
        fields = [("name", ctypes.c_char * 64), ("K", ctypes.c_int64)]
        self.saved = dict(gentest.param)
        self.saved_args = dict(gentest.args)
        self.saved_testcases = set(gentest.testcases)
        gentest.param["Arguments"] = type("Arguments", (ctypes.Structure,), {"_fields_": fields})

    def tearDown(self):
        gentest.param.clear()
        gentest.param.update(self.saved)
        gentest.args.clear()
        gentest.args.update(self.saved_args)
        gentest.testcases.clear()
        gentest.testcases.update(self.saved_testcases)

    def test_unknown_key_names_the_test_and_key(self):
        # A YAML flow mapping written "K:1" yields the key "K:1", not K.
        with self.assertRaises(SystemExit) as ctx:
            gentest.write_test({"name": "grid_limit", "K:1": None})
        self.assertIn("grid_limit", str(ctx.exception.code))
        self.assertIn("K:1", str(ctx.exception.code))

    def test_profile_log_keys_are_ignored(self):
        out = io.BytesIO()
        gentest.args.update(outfile=out, signature_written=True)
        record = {"name": "replay", "K": 3}
        record.update({key: True for key in gentest.PROFILE_LOG_KEYS})
        gentest.write_test(record)
        self.assertEqual(out.getvalue(), bytes(gentest.param["Arguments"](b"replay", 3)))

    def test_unknown_key_is_rejected_alongside_profile_log_keys(self):
        with self.assertRaises(SystemExit) as ctx:
            gentest.write_test({"name": "replay", "K": 3, "call_count": 1, "swizzle_A": True})
        self.assertIn("swizzle_A", str(ctx.exception.code))
        self.assertNotIn("call_count", str(ctx.exception.code))


class DecodeSolutionUidTests(unittest.TestCase):
    def test_zero_selects_every_solution(self):
        self.assertEqual(gentest.decode_solution_uid(0), 0)
        self.assertEqual(gentest.decode_solution_uid("0"), 0)

    def test_the_text_of_zero_is_rejected(self):
        # 0u0 is written for a solution without a UID; reading it as 0 would
        # turn a pinned case into a search.
        for value in ("0u0", "0U0"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    gentest.decode_solution_uid(value)

    def test_base62_text_decodes_to_its_value(self):
        # The same values the C++ format_solution_uid test and SolutionIdGen use.
        self.assertEqual(gentest.decode_solution_uid("0uz"), 61)
        self.assertEqual(gentest.decode_solution_uid("0u10"), 62)
        self.assertEqual(gentest.decode_solution_uid("0u3E"), 200)
        self.assertEqual(gentest.decode_solution_uid("0uLygHa16AHYF"), (1 << 64) - 1)

    def test_uppercase_prefix_is_accepted(self):
        self.assertEqual(gentest.decode_solution_uid("0U3E"), 200)

    def test_yaml_zero_is_checked_as_written(self):
        # YAML loads all of these as the integer 0; only 0 asks for a search.
        load = lambda text: gentest.YamlLoader(f"solution_uid: {text}").get_single_data()
        self.assertEqual(gentest.decode_solution_uid(load("0")["solution_uid"]), 0)
        self.assertEqual(gentest.decode_solution_uid(load("'0'")["solution_uid"]), 0)
        for text in ("00", "0x0", "0b0", "-0", "+0"):
            with self.subTest(text=text):
                value = load(text)["solution_uid"]
                self.assertEqual(value, 0)
                with self.assertRaisesRegex(ValueError, re.escape(f"SolutionUID {text} is not 0")):
                    gentest.decode_solution_uid(value)

    def test_nonzero_integer_or_other_type_is_a_type_error(self):
        for value in (5, True, 1.5, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    gentest.decode_solution_uid(value)

    def test_malformed_text_is_a_value_error(self):
        for value in ("3E", "0u", "1u3E", "0u03E", "0u3-", "0uLygHa16AHYG"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    gentest.decode_solution_uid(value)


class SolutionUidFieldTests(unittest.TestCase):
    def setUp(self):
        fields = [
            ("name", ctypes.c_char * 64),
            ("solution_uid", ctypes.c_uint64),
            ("algo_method", ctypes.c_int32),
        ]
        self.saved = dict(gentest.param)
        self.saved_args = dict(gentest.args)
        self.saved_testcases = set(gentest.testcases)
        gentest.param["Arguments"] = type("Arguments", (ctypes.Structure,), {"_fields_": fields})

    def tearDown(self):
        gentest.param.clear()
        gentest.param.update(self.saved)
        gentest.args.clear()
        gentest.args.update(self.saved_args)
        gentest.testcases.clear()
        gentest.testcases.update(self.saved_testcases)

    def test_base62_uid_is_written_as_its_value(self):
        out = io.BytesIO()
        gentest.args.update(outfile=out, signature_written=True)
        gentest.write_test({"name": "by_uid", "solution_uid": "0u3E", "algo_method": 3})
        self.assertEqual(out.getvalue(), bytes(gentest.param["Arguments"](b"by_uid", 200, 3)))

    def test_malformed_uid_names_the_field(self):
        with self.assertRaises(SystemExit) as ctx:
            gentest.write_test({"name": "by_uid", "solution_uid": "0u03E", "algo_method": 3})
        self.assertIn("ValueError", str(ctx.exception.code))
        self.assertIn("solution_uid", str(ctx.exception.code))

    def test_uid_without_uid_method_names_both_fields(self):
        for method in (0, 1, 2):
            with self.subTest(algo_method=method):
                with self.assertRaises(SystemExit) as ctx:
                    gentest.write_test(
                        {"name": "by_uid", "solution_uid": "0u3E", "algo_method": method}
                    )
                self.assertIn("solution_uid 0u3E", str(ctx.exception.code))
                self.assertIn(f"algo_method: {method}", str(ctx.exception.code))

    def test_zero_uid_needs_no_uid_method(self):
        out = io.BytesIO()
        gentest.args.update(outfile=out, signature_written=True)
        for uid in (0, "0"):
            with self.subTest(solution_uid=uid):
                gentest.write_test({"name": "default", "solution_uid": uid, "algo_method": 0})
        self.assertEqual(out.getvalue(), bytes(gentest.param["Arguments"](b"default", 0, 0)))


if __name__ == "__main__":
    unittest.main()
