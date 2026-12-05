# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Tests for the two compatibility contracts (src/abi.py, cpp/include/rocke/abi.h).
#
# What these are really defending is a deployment property that no single-process
# test can observe directly: a bundle written today will be read by an engine
# built at some other time, in either direction. So the tests are written around
# the two questions that actually decide whether that goes wrong.
#
#   Does an engine refuse what it would misread?  A future artifact must be
#   refused by BOTH engines, with an error that says "too old", and it must be
#   refused before any output is produced.
#
#   Does it refuse anything MORE than that?  This is the expensive failure and
#   the reason min_reader is derived from content rather than stamped from the
#   generator's own version: an artifact using only old constructs must stay
#   readable no matter how new the generator was.
#
#   python3 -m unittest rocke.portable_ir.tests.test_abi

import ctypes
import os
import unittest
from unittest.mock import patch

from rocke.core.native_engine import BINARY_ABI, check_binary_abi
from rocke.portable_ir.examples import recipe_toy
from rocke.portable_ir.src import abi
from rocke.portable_ir.src.recipe_bundle import cbor_encode
from rocke.portable_ir.utils.recipe_expand import ExpandError, expand_recipe
from rocke.tests.lanes import skip_until_shared_engine

ARCHS = ("gfx942", "gfx950")

SPEC = {"D": 4, "dtype": "f32"}


def from_the_future(artifact, bump=1):
    """An artifact as a NEWER generator would have written it.

    Written by hand rather than through abi.stamp because stamp refuses to
    over-claim: a level-N generator cannot honestly require level N+1, since it
    does not know any N+1 construct to have used. Forging the block here is the
    point -- it is the only way to stand in for the deployment this whole scheme
    exists for, an engine meeting a bundle from a build it has never seen."""
    out = dict(artifact)
    out["abi"] = {
        "min_reader": abi.RECIPE_ABI + bump,
        "writer": abi.RECIPE_ABI + bump,
        "engine": "99.0.0+future",
        "build_id": "f" * 12,
    }
    return out


class _StubFunction:
    """A loaded C entry point: ctypes lets the caller set these two attributes."""

    argtypes = None
    restype = None

    def __init__(self, result):
        self._result = result

    def __call__(self):
        return self._result


class _StubLibrary:
    """A shared library that reports a given binary ABI, or none at all."""

    def __init__(self, reports=None):
        if reports is not None:
            self.rocke_abi_version = _StubFunction(reports)


class TestBinaryAbiRefusal(unittest.TestCase):
    """A library from another build is refused before any struct is touched.

    The binary ABI cannot be defended by reading the artifact: a ctypes caller
    or a compiled client passes arguments and indexes arrays by the header it
    was built against, so the one thing that stops a mismatch is comparing the
    two versions up front. These pin that comparison in both directions,
    because "the library is older" and "the library is newer" are two different
    deployments with the same failure.
    """

    def _adopt(self, reports):
        check_binary_abi(_StubLibrary(reports), "/stub/librocke.so")

    def test_a_library_built_for_this_abi_is_accepted(self):
        self._adopt(BINARY_ABI)

    def test_a_newer_library_is_refused(self):
        """Old bindings meeting a new library: the case a struct growing makes real.

        rocke_mma_op_t gained fields at the end, so a client that indexes the
        array it hands out by the old element size reads from the middle of the
        next element -- which still passes every check the client makes unless
        this one refuses first."""
        with self.assertRaises(RuntimeError) as cm:
            self._adopt(BINARY_ABI + 1)
        self.assertIn(f"binary ABI v{BINARY_ABI + 1}", str(cm.exception))

    def test_an_older_library_is_refused(self):
        with self.assertRaises(RuntimeError) as cm:
            self._adopt(BINARY_ABI - 1)
        self.assertIn(f"binary ABI v{BINARY_ABI - 1}", str(cm.exception))

    def test_previous_native_layout_is_refused_before_binding(self):
        """Every earlier native layout from ABI 8 on is refused by the one
        loader before any binding is attached, and is not kept."""
        from rocke.core import native_engine

        loaded = (native_engine._engine, native_engine._engine_path)
        native_engine._engine, native_engine._engine_path = None, None
        try:
            for reports in range(8, BINARY_ABI):
                with (
                    self.subTest(reports=reports),
                    patch.object(
                        native_engine.ctypes,
                        "CDLL",
                        return_value=_StubLibrary(reports),
                    ),
                    patch.object(native_engine, "check_build_id"),
                    patch.object(native_engine, "_bind") as bind,
                ):
                    with self.assertRaisesRegex(RuntimeError, f"binary ABI v{reports}"):
                        native_engine.load_shared_engine("/stub/librocke.so")
                    bind.assert_not_called()
                    self.assertIsNone(native_engine.loaded_shared_engine_path())
        finally:
            native_engine._engine, native_engine._engine_path = loaded

    def test_pre_indexed_mma_library_is_refused(self):
        """ABI 5 lacks the indexed MMA layout even with buffer-capable views."""
        with self.assertRaises(RuntimeError) as cm:
            self._adopt(5)
        self.assertIn("binary ABI v5", str(cm.exception))

    def test_a_library_with_no_version_export_is_refused(self):
        """Predating the contract is itself the mismatch, not a reason to skip it."""
        with self.assertRaises(RuntimeError) as cm:
            self._adopt(None)
        self.assertIn("predates", str(cm.exception))


class TestMinReaderDerivation(unittest.TestCase):
    def test_ordinary_recipe_is_level_one(self):
        """The property that keeps a generator upgrade from being a flag day:
        a recipe using only long-standing constructs declares the floor, so
        every engine ever built can still read it."""
        self.assertEqual(abi.recipe_min_reader(recipe_toy.make_recipe()), 1)

    def test_stamp_is_derived_not_asserted(self):
        stamped = abi.stamp(recipe_toy.make_recipe(), engine="test")
        self.assertEqual(stamped["abi"]["min_reader"], 1)
        self.assertEqual(stamped["abi"]["writer"], abi.RECIPE_ABI)

    def test_unregistered_op_refuses_to_stamp(self):
        """A generator that cannot describe what it just emitted must not make
        compatibility claims about it. This is the one part of registry drift a
        machine can catch."""
        r = recipe_toy.make_recipe()
        r["program"].append({"op": "tensor.teleport", "bind": "x"})
        with self.assertRaises(abi.AbiError) as cm:
            abi.stamp(r)
        self.assertIn("tensor.teleport", str(cm.exception))
        # ...and inspection of a foreign recipe stays possible.
        self.assertEqual(abi.recipe_min_reader(r, strict=False), 1)

    def test_stamp_refuses_to_over_claim(self):
        """A generator cannot honestly require a reader newer than itself: it
        knows no construct that would justify it, so the claim could only be a
        mistake, and it would strand the artifact on every engine in existence."""
        with self.assertRaises(abi.AbiError):
            abi.stamp(recipe_toy.make_recipe(), min_reader=abi.RECIPE_ABI + 1)

    def test_list_kernel_attr_needs_level_two(self):
        """A level-1 engine drops a list-tagged kernel attr without complaint,
        so a cluster_dims kernel would launch unclustered there."""
        r = recipe_toy.make_recipe()
        r["attrs"] = dict(
            r.get("attrs") or {},
            cluster_dims={
                "t": "l",
                "v": [{"_": {"t": "i", "v": n}} for n in (2, 1, 1)],
            },
        )
        self.assertEqual(abi.recipe_min_reader(r), 2)
        self.assertEqual(abi.stamp(r, engine="test")["abi"]["min_reader"], 2)

    def test_integer_kernel_attrs_stay_level_one(self):
        r = recipe_toy.make_recipe()
        r["attrs"] = dict(r.get("attrs") or {}, waves_per_eu={"t": "i", "v": 2})
        self.assertEqual(abi.recipe_min_reader(r), 1)

    def test_bool_float_and_string_kernel_attrs_need_level_five(self):
        """An engine below level 5 drops a bool-, float- or string-tagged
        kernel attr without complaint, so a kernel with lds_alias_scopes would
        replay without its LDS alias scopes there."""
        for name, value in (
            ("lds_alias_scopes", {"t": "b", "v": True}),
            ("denormal_scale", {"t": "f", "v": 0.5}),
            ("agpr_alloc", {"t": "s", "v": "0,0"}),
        ):
            with self.subTest(attr=name):
                r = recipe_toy.make_recipe()
                r["attrs"] = dict(r.get("attrs") or {}, **{name: value})
                self.assertEqual(abi.recipe_min_reader(r), 5)

    def test_exact_workgroup_size_needs_level_four(self):
        """A lowerer older than workgroup_size ignores it and sizes the kernel
        for max_workgroup_size, so a recorded kernel stating it must not reach
        that engine. Recorded from a real kernel, as a generator would."""
        from rocke.core.ir import F32, IRBuilder, PtrType
        from rocke.portable_ir.src.kerneldef_to_recipe import kerneldef_to_recipe

        b = IRBuilder("exact_block")
        b.kernel.attrs["workgroup_size"] = 64
        x = b.param("X", PtrType(F32, "global"))
        b.global_store(x, b.thread_id_x(), b.const_f32(0.0), align=4)
        b.ret()
        r = kerneldef_to_recipe(b.kernel)
        self.assertEqual(abi.recipe_min_reader(r), 4)
        self.assertEqual(abi.stamp(r, engine="test")["abi"]["min_reader"], 4)
        # The upper-bound attr every older lowerer knows stays at the floor.
        del b.kernel.attrs["workgroup_size"]
        b.kernel.attrs["max_workgroup_size"] = 64
        self.assertEqual(abi.recipe_min_reader(kerneldef_to_recipe(b.kernel)), 1)

    def test_parameter_facts_need_level_four(self):
        """A reader older than parameter facts drops the param attrs it does
        not know, so it would plan a launch that checks none of them. One fact
        on one parameter is enough; pointer attributes alone stay at the floor.
        Recorded from a real kernel, as a generator would."""
        from rocke.core.ir import F32, I32, IRBuilder, PtrType
        from rocke.portable_ir.src.kerneldef_to_recipe import kerneldef_to_recipe

        def recorded(**facts):
            b = IRBuilder("stated_facts")
            x = b.param("X", PtrType(F32, "global"), noalias=True, align=16)
            b.param("M", I32, **facts)
            b.global_store(x, b.thread_id_x(), b.const_f32(0.0), align=4)
            b.ret()
            return kerneldef_to_recipe(b.kernel)

        self.assertEqual(abi.recipe_min_reader(recorded()), 1)
        for facts in ({"ge": 1}, {"multiple_of": 64}, {"eq": 128}):
            with self.subTest(facts=facts):
                r = recorded(**facts)
                self.assertEqual(abi.recipe_min_reader(r), 4)
                self.assertEqual(abi.stamp(r, engine="test")["abi"]["min_reader"], 4)

    def test_finds_constructs_nested_in_compile_time_bodies(self):
        """static_for bodies are where most of a rolled recipe lives, so a walk
        that only looked at the top level would report the floor for almost
        everything and the gate would be decorative."""
        r = recipe_toy.make_recipe()
        body = next(i for i in r["program"] if i["op"] == "static_for")["body"]
        body.append({"op": "tensor.teleport"})
        with self.assertRaises(abi.AbiError):
            abi.stamp(r)


class TestRegistryIsComplete(unittest.TestCase):
    def test_registry_lists_exactly_the_ops_the_expander_implements(self):
        """Reads the expander's source on purpose.

        The registry is only load-bearing if it keeps up with the engines, and
        the failure mode is silent: an op added to both VMs but not registered
        still works, so nothing complains until the day someone needs the level
        it should have carried. Recovering the dispatch table from source is
        crude, but it fails the moment the two fall out of step, which no test
        written against behaviour would."""
        import inspect
        import re

        from rocke.portable_ir.utils import recipe_expand

        src = inspect.getsource(recipe_expand._Expander._instr)
        implemented = set(re.findall(r'op == "([a-z0-9_]+)"', src))
        self.assertEqual(
            implemented,
            set(abi.INSTR_OPS),
            "abi.INSTR_OPS and the expander's dispatch have diverged; add the "
            "op to the registry in the change that adds it to the VMs",
        )


class TestReaderCheck(unittest.TestCase):
    def test_absent_block_means_level_one(self):
        """Recipes recorded before the block existed must stay readable."""
        abi.check(recipe_toy.make_recipe())
        self.assertTrue(expand_recipe(recipe_toy.make_recipe(), SPEC)["program"])

    def test_future_artifact_refused(self):
        future = from_the_future(recipe_toy.make_recipe())
        with self.assertRaises(abi.AbiError) as cm:
            abi.check(future)
        self.assertIn(f">= {abi.RECIPE_ABI + 1}", str(cm.exception))

    def test_expander_refuses_a_future_recipe(self):
        future = from_the_future(recipe_toy.make_recipe())
        with self.assertRaises(abi.AbiError):
            expand_recipe(future, SPEC)

    def test_expander_now_checks_schema(self):
        """The C VM always checked this and the Python mirror did not, so the
        oracle would replay recipes the engine it mirrors refuses."""
        r = dict(recipe_toy.make_recipe(), schema="rocke.recipe/v2")
        with self.assertRaises(ExpandError) as cm:
            expand_recipe(r, SPEC)
        self.assertIn("schema", str(cm.exception))

    def test_provenance_is_not_compared(self):
        """A newer writer with old content stays readable. If this ever fails,
        someone has started comparing `writer` or `engine`, and every deployed
        engine is about to reject every new bundle."""
        r = abi.stamp(recipe_toy.make_recipe(), engine="99.0.0+future")
        r["abi"]["writer"] = abi.RECIPE_ABI + 5
        abi.check(r)
        self.assertTrue(expand_recipe(r, SPEC)["program"])


def _online_lib():
    from rocke.portable_ir.src import online

    return online.resolve_library_path(build=False)


class TestCEngineAgrees(unittest.TestCase):
    """The C engine has to make the same admission decisions as the Python one.

    A version scheme that the two engines interpret differently is worse than
    none: it would license exactly the mixed-build deployment it exists to stop."""

    @classmethod
    def setUpClass(cls):
        library = _online_lib()
        if library is None:
            skip_until_shared_engine("no shared librocke; run online.build_lib()")
        os.environ["ROCKE_ONLINE_LIB"] = library
        from rocke.portable_ir.src import online

        cls.online = online
        cls.lib = online.load()

    def test_levels_match_the_python_mirror(self):
        """src/abi.py and rocke.core.native_engine hard-code the two numbers;
        cpp/include/rocke/abi.h defines them. Nothing but this test stops the
        two from drifting apart, and a Python generator that thought it was
        newer than the engine would stamp artifacts the engine then refuses."""
        self.assertEqual(self.lib.rocke_abi_version(), BINARY_ABI)
        self.assertEqual(self.lib.rocke_recipe_abi_level(), abi.RECIPE_ABI)

    def test_non_int_returns_have_an_explicit_restype(self):
        """Every entry point whose return is not an int must say so.

        ctypes defaults an unset restype to c_int and reads four bytes back. For
        a one-byte `bool` that means three bytes of whatever was left in the
        register: an -O0 build tends to zero them and the binding looks correct,
        while an optimized build does not and `bool(...)` reports true for a
        function that returned false. Exactly that shipped here for a while,
        passing every local run and failing only under the gates' release build,
        so the restypes are pinned rather than trusted."""
        want = {
            "rocke_bundle_contains": ctypes.c_bool,
            "rocke_launch_plan_geometry": ctypes.c_bool,
            "rocke_launch_plan_cluster": ctypes.c_bool,
            "rocke_launch_plan_kernel_name": ctypes.c_char_p,
            "rocke_launch_plan_kernarg_size": ctypes.c_uint,
            "rocke_engine_version": ctypes.c_char_p,
            "rocke_build_id": ctypes.c_char_p,
        }
        for name, restype in want.items():
            self.assertIs(getattr(self.lib, name).restype, restype, name)
        self.assertIsNone(self.lib.rocke_online_free.restype)

    def test_bundles_record_real_provenance(self):
        """Provenance is obtained through a soft path, so its failure mode is an
        empty string rather than an error -- which is how it first shipped
        blank, the getters having never been given a ctypes restype. A bundle
        built where an engine exists must name it, or the field is decoration
        and the first artifact that needs tracing down cannot be."""
        from rocke.portable_ir.src.recipe_bundle import build_bundle

        for arch in ARCHS:
            with self.subTest(arch=arch):
                block = build_bundle(
                    [{"key": "toy", "arch": arch, "recipe": recipe_toy.make_recipe()}]
                )["abi"]
                self.assertTrue(block["engine"], "engine version stamped empty")
                self.assertTrue(block["build_id"], "build id stamped empty")
                self.assertEqual(block["min_reader"], 1)

    def test_c_vm_refuses_a_future_recipe(self):
        future = from_the_future(recipe_toy.make_recipe())
        with self.assertRaises(RuntimeError) as cm:
            self.online.recipe_cbor_to_llvm(
                cbor_encode(future), ints={"D": 4}, strs={"dtype": "f32"}
            )
        self.assertIn("recipe reader >=", str(cm.exception))

    def test_c_vm_refuses_a_kernel_attr_it_cannot_read(self):
        """A kernel attr whose value does not match its tag is refused, not
        dropped: a dropped attr builds a different kernel."""
        r = recipe_toy.make_recipe()
        r["attrs"] = dict(r.get("attrs") or {}, lds_alias_scopes={"t": "b", "v": 3})
        with self.assertRaises(RuntimeError) as cm:
            self.online.recipe_cbor_to_llvm(
                cbor_encode(r), ints={"D": 4}, strs={"dtype": "f32"}
            )
        self.assertIn(
            "kernel attr 'lds_alias_scopes' failed - tag=\"b\", expected a bool value",
            str(cm.exception),
        )
        r["attrs"]["lds_alias_scopes"] = {"t": "q", "v": True}
        with self.assertRaises(RuntimeError) as cm:
            self.online.recipe_cbor_to_llvm(
                cbor_encode(r), ints={"D": 4}, strs={"dtype": "f32"}
            )
        self.assertIn(
            "kernel attr 'lds_alias_scopes' failed - tag=\"q\", expected one of",
            str(cm.exception),
        )

    def test_c_importer_refuses_a_kernel_attr_it_cannot_read(self):
        """The IR JSON importer refuses the same kernel attrs: one whose value
        does not match its tag, one with an unknown tag and one without a
        value, where it used to drop them."""
        import json

        from rocke.core import ir_export
        from rocke.core.ir import F32, IRBuilder, PtrType

        b = IRBuilder("attr_probe")
        x = b.param("X", PtrType(F32, "global"))
        b.global_store(x, b.thread_id_x(), b.const_f32(0.0), align=4)
        b.ret()
        for value, message in (
            ({"t": "b", "v": 3}, 'tag="b", expected a bool value'),
            ({"t": "q", "v": True}, 'tag="q", expected one of'),
            ({"t": "b"}, "missing t/v, expected both"),
        ):
            with self.subTest(value=value):
                exported = json.loads(ir_export.export_kernel_ir_json(b.kernel))
                exported["kernel"]["attrs"]["lds_alias_scopes"] = value
                with self.assertRaises(RuntimeError) as cm:
                    self.online.ir_json_to_llvm(json.dumps(exported), arch="gfx942")
                self.assertIn(
                    f"kernel attr 'lds_alias_scopes' failed - {message}",
                    str(cm.exception),
                )

    def test_c_vm_accepts_a_stamped_current_recipe(self):
        """Stamping must be free: the block is metadata, so an artifact that
        carries it lowers exactly as one that does not."""
        plain = recipe_toy.make_recipe()
        stamped = abi.stamp(plain, engine="test")
        a, _ = self.online.recipe_cbor_to_llvm(
            cbor_encode(plain), ints={"D": 4}, strs={"dtype": "f32"}
        )
        b, _ = self.online.recipe_cbor_to_llvm(
            cbor_encode(stamped), ints={"D": 4}, strs={"dtype": "f32"}
        )
        self.assertEqual(a, b)

    def test_future_bundle_refused_before_lookup(self):
        for arch in ARCHS:
            with self.subTest(arch=arch):
                bundle = from_the_future(
                    {
                        "schema": "rocke.bundle/v1",
                        "entries": [
                            {
                                "key": "toy",
                                "arch": arch,
                                "recipe": recipe_toy.make_recipe(),
                            }
                        ],
                    }
                )
                blob = cbor_encode(bundle)
                with self.assertRaises(RuntimeError) as cm:
                    self.online.bundle_cbor_to_llvm(
                        blob, "toy", arch=arch, ints={"D": 4}, strs={"dtype": "f32"}
                    )
                self.assertIn("recipe reader >=", str(cm.exception))

    def test_guard_check_reports_too_old_as_error_not_refusal(self):
        """A caller must be able to tell a deployment problem from an
        unsupported shape: the first is fixed by shipping matched artifacts, the
        second by routing elsewhere. Answering 'refused' here would file the
        former under the latter and nobody would ever look."""
        for arch in ARCHS:
            with self.subTest(arch=arch):
                bundle = {
                    "schema": "rocke.bundle/v1",
                    "entries": [
                        {
                            "key": "toy",
                            "arch": arch,
                            "recipe": from_the_future(recipe_toy.make_recipe()),
                        }
                    ],
                }
                blob = cbor_encode(bundle)
                with self.assertRaises(RuntimeError) as cm:
                    self.online.check_bundle_guard(
                        blob, "toy", arch=arch, ints={"D": 4}, strs={"dtype": "f32"}
                    )
                self.assertIn("recipe reader >=", str(cm.exception))


class TestRecipeAbi6Attrs(unittest.TestCase):
    """Explicit ABI-6 attributes (wait pred!='eq', global_store ordering) and strict=False safety."""

    def test_abi6_attrs_and_strict_false_guards(self):
        def _recipe(program, attrs=None):
            return {
                "schema": "rocke.recipe/v1",
                "kernel_name_fmt": "abi6_attr_check",
                "spec": [],
                "attrs": {} if attrs is None else attrs,
                "program": [
                    {
                        "op": "param",
                        "name": "p",
                        "type": {
                            "kind": "ptr",
                            "pointee": "i32",
                            "space": "global",
                        },
                        "bind": "p",
                    },
                    {"op": "param", "name": "i", "type": "i32", "bind": "i"},
                    {"op": "param", "name": "v", "type": "i32", "bind": "v"},
                    *program,
                    {"op": "ret"},
                ],
            }

        # Plain global_store_typed & default pred="eq" wait stay at reader 1
        plain_store = _recipe(
            [
                {
                    "op": "emit",
                    "opcode": "memref.global_store_typed",
                    "in": ["p", "i", "v"],
                    "attrs": {"align": {"t": "i", "v": 4}},
                }
            ]
        )
        self.assertEqual(abi.recipe_min_reader(plain_store), 1)

        eq_wait = _recipe(
            [
                {
                    "op": "emit",
                    "opcode": "memref.global_flag_wait_eq",
                    "in": ["p", "i", "v"],
                    "attrs": {
                        "scope": {"t": "s", "v": "system"},
                        "pred": {"t": "s", "v": "eq"},
                    },
                }
            ]
        )
        self.assertEqual(abi.recipe_min_reader(eq_wait), 1)

        # Ordered store & pred="sge" wait stamp reader 6
        ordered_store = _recipe(
            [
                {
                    "op": "emit",
                    "opcode": "memref.global_store_typed",
                    "in": ["p", "i", "v"],
                    "attrs": {
                        "align": {"t": "i", "v": 4},
                        "ordering": {"t": "s", "v": "release"},
                    },
                }
            ]
        )
        self.assertEqual(abi.recipe_min_reader(ordered_store), 6)

        sge_wait = _recipe(
            [
                {
                    "op": "emit",
                    "opcode": "memref.global_flag_wait_eq",
                    "in": ["p", "i", "v"],
                    "attrs": {
                        "scope": {"t": "s", "v": "system"},
                        "pred": {"t": "s", "v": "sge"},
                    },
                }
            ]
        )
        self.assertEqual(abi.recipe_min_reader(sge_wait), 6)

        # strict=False handles malformed foreign attrs/ops without crashing
        for bad_attrs in ([1], {"foo": {"t": []}}):
            self.assertEqual(
                abi.recipe_min_reader(_recipe([], attrs=bad_attrs), strict=False), 1
            )
        bad_op = _recipe([{"op": []}])
        self.assertEqual(abi.recipe_min_reader(bad_op, strict=False), 1)


if __name__ == "__main__":
    unittest.main()
